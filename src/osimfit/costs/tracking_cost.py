import casadi as ca
import numpy as np
import opensim as osim

from ..data_sources import Trial
from .cost import Cost, CostCache, CostEvaluation, CostWorkspace, TrialSample
from .losses import SquaredLoss, TrackingLoss
from .tracking_terms import FrameTrackingTerm, MarkerTrackingTerm, TrackingTaskSet


class TrackingCost(Cost):
    """
    The weighted, squared error between the model's markers and frames and a trial's
    reference data, as a function of the model's generalized coordinates. Evaluated
    through a `CostFunction` whose context is one sample's `TrackingTaskSet`. Position
    errors are evaluated using a choice of `TrackingLoss`, either a standard squared
    error (`SquaredLoss`) or a robust loss (e.g., `HuberLoss` or `PseudoHuberLoss`) that
    reduces the influence of outlier data. Orientation errors always use a squared loss.

    Parameters
    ----------
    position_weight: float, optional
        Overall weight on marker and frame-origin position errors. Default is 1.0.
    orientation_weight: float, optional
        Overall weight on frame orientation errors. Default is 1.0.
    marker_weights: dict[str, float], optional
        Per-marker factors on the position error, keyed by the marker label (i.e., the
        osim.Model component path) model component path. Each multiplies with the
        overall `position_weight`. Absent markers use a weight of 1.0.
    frame_position_weights: dict[str, float], optional
        Per-frame factors on the frame position error, keyed by the frame label (i.e.,
        the osim.Model component path) model component path. Each multiplies with the
        overall `position_weight`. Absent frames use a weight of 1.0.
    frame_orientation_weights: dict[str, float], optional
        Per-frame factors on the frame orientation error, keyed by the frame label
        (i.e., the osim.Model component path) model component path. Each multiplies with
        the overall `orientation_weight`. Absent frames use a weight of 1.0.
    position_loss: TrackingLoss, optional
        The loss applied to each marker and frame-origin position residual. Default is
        `SquaredLoss()`.
    """

    requires_sample = True
    required_inputs = frozenset({'coordinates'})

    def __init__(self, position_weight: float = 1.0,
                 orientation_weight: float = 1.0,
                 marker_weights: dict[str, float] = None,
                 frame_position_weights: dict[str, float] = None,
                 frame_orientation_weights: dict[str, float] = None,
                 position_loss: TrackingLoss = SquaredLoss()):
        self.position_weight = position_weight
        self.orientation_weight = orientation_weight
        self.marker_weights = dict(marker_weights or {})
        self.frame_position_weights = dict(frame_position_weights or {})
        self.frame_orientation_weights = dict(frame_orientation_weights or {})
        self.position_loss = position_loss

    def get_marker_weight(self, marker_path: str) -> float:
        return self.position_weight * self.marker_weights.get(marker_path, 1.0)

    def get_frame_weights(self, frame_path: str) -> tuple[float, float]:
        return (self.position_weight
                * self.frame_position_weights.get(frame_path, 1.0),
                self.orientation_weight
                * self.frame_orientation_weights.get(frame_path, 1.0))

    def expression(self, workspace: CostWorkspace,
                   evaluation: CostEvaluation) -> ca.MX:
        return self.callback(workspace, evaluation)

    def create_context(self, cache: CostCache,
                       sample: TrialSample | None = None) -> TrackingTaskSet:
        """Prepare the reference tasks for one sample in the owning workspace."""
        if sample is None:
            raise ValueError(f'{type(self).__name__} requires a trial sample.')
        return self.create_tracking_task_set(cache, sample.trial, sample.index)

    def create_tracking_task_set(self, cache: CostCache, trial: Trial,
                                 itime: int) -> TrackingTaskSet:
        """
        Register this cost's marker and frame tasks for one time sample of one trial.

        Parameters
        ----------
        cache: CostCache
            The solver's cache, which supplies the memoized `StationCache` of each
            tracked marker and frame.
        trial: Trial
            The trial supplying the reference data.
        itime: int
            Index of the time sample within `trial` to track.
        """
        tracking_task_set = TrackingTaskSet(
            MarkerTrackingTerm(cache.mc, self.position_loss),
            FrameTrackingTerm(cache.mc, self.position_loss))

        for data in trial.frame_data:
            for iframe, frame_path in enumerate(data.labels):
                frame_position_weight, frame_orientation_weight = \
                    self.get_frame_weights(frame_path)
                tracking_task_set.frame_term.add_frame(
                    frame_path,
                    data.positions.getRowAtIndex(itime).getElt(0, iframe),
                    data.orientations.getRowAtIndex(itime).getElt(0, iframe),
                    position_weight=frame_position_weight,
                    orientation_weight=frame_orientation_weight,
                    station_cache=cache.frame_cache(frame_path))

        for data in trial.marker_data:
            for imarker, marker_path in enumerate(data.labels):
                tracking_task_set.marker_term.add_marker(
                    marker_path,
                    data.positions.getRowAtIndex(itime).getElt(0, imarker),
                    weight=self.get_marker_weight(marker_path),
                    station_cache=cache.station_cache(marker_path))

        return tracking_task_set

    def _apply_state(self, cache: CostCache, state: osim.State,
                     context: TrackingTaskSet, values: dict[str, np.ndarray]):
        """
        Apply the input coordinates to the model state and realize the system to the
        position stage.
        """
        q = np.zeros(state.getNQ())
        q[cache.mc.coordinate_q_indexes] = values['coordinates']
        state.setQ(osim.Vector.createFromMat(q))
        cache.mc.model.realizePosition(state)

    def calc_value(self, cache, state, context, values):
        self._apply_state(cache, state, context, values)
        return (context.marker_term.calc_error(state) +
                context.frame_term.calc_error(state))

    def calc_jacobian(self, cache, state, context, values):
        self._apply_state(cache, state, context, values)
        inputs = self.input_names()
        marker_jacobian = context.marker_term.calc_jacobian(state, inputs)
        frame_jacobian = context.frame_term.calc_jacobian(state, inputs)
        return {name: marker_jacobian[name] + frame_jacobian[name] for name in inputs}


class BilevelCost(TrackingCost):
    """
    The tracking cost of `TrackingCost`, as a function of the model's generalized
    coordinates, its body scales, its per-marker/frame XYZ placement offsets, and its
    joint-level geometry (e.g., ellipsoid radii).

    Parameters
    ----------
    position_weight, orientation_weight, marker_weights, frame_position_weights,
    frame_orientation_weights, position_loss
        See `TrackingCost`, which defines the weighting and loss these costs apply.
    """
    required_inputs = frozenset(
        {'coordinates', 'body_scales', 'marker_offsets', 'frame_offsets',
         'ellipsoid_radii_scales', 'beam_length_scales'})

    def validate(self, workspace: CostWorkspace) -> None:
        """Require every offset group to be tracked in at least one prepared sample."""
        tracking_task_sets = workspace.contexts(self)

        def assert_used(used, offset_groups, label):
            for i, group in enumerate(offset_groups):
                if i not in used:
                    raise ValueError(
                        f'{label.capitalize()} offset group {group.component_paths} is '
                        f'not tracked by any registered {label} in any trial; its '
                        f'offset would be unconstrained.')

        used_markers = {g for tracking_task_set in tracking_task_sets
                        for g in tracking_task_set.marker_term.offset_group_indexes
                        if g is not None}
        used_frames = {g for tracking_task_set in tracking_task_sets
                       for g in tracking_task_set.frame_term.offset_group_indexes
                       if g is not None}
        assert_used(used_markers, workspace.cache.mc.marker_offset_groups, 'marker')
        assert_used(used_frames, workspace.cache.mc.frame_offset_groups, 'frame')

    def create_tracking_task_set(self, cache: CostCache, trial: Trial,
                                 itime: int) -> TrackingTaskSet:
        mc = cache.mc
        tracking_task_set = TrackingTaskSet(
            MarkerTrackingTerm(mc, self.position_loss),
            FrameTrackingTerm(mc, self.position_loss))
        marker_index_of = {path: i for i, grp in enumerate(mc.marker_offset_groups)
                           for path in grp.component_paths}
        frame_index_of = {path: i for i, grp in enumerate(mc.frame_offset_groups)
                          for path in grp.component_paths}

        for data in trial.frame_data:
            for iframe, frame_path in enumerate(data.labels):
                frame_position_weight, frame_orientation_weight = \
                    self.get_frame_weights(frame_path)
                tracking_task_set.frame_term.add_frame(
                    frame_path,
                    data.positions.getRowAtIndex(itime).getElt(0, iframe),
                    data.orientations.getRowAtIndex(itime).getElt(0, iframe),
                    position_weight=frame_position_weight,
                    orientation_weight=frame_orientation_weight,
                    offset_group_index=frame_index_of.get(frame_path),
                    station_cache=cache.frame_cache(frame_path))

        for data in trial.marker_data:
            for imarker, marker_path in enumerate(data.labels):
                tracking_task_set.marker_term.add_marker(
                    marker_path,
                    data.positions.getRowAtIndex(itime).getElt(0, imarker),
                    weight=self.get_marker_weight(marker_path),
                    offset_group_index=marker_index_of.get(marker_path),
                    station_cache=cache.station_cache(marker_path))

        return tracking_task_set

    def _apply_state(self, cache: CostCache, state: osim.State,
                     context: TrackingTaskSet, values: dict[str, np.ndarray]):
        """
        Apply input coordinates, body-scale variables, offset variables, and
        joint-level variables (ellipsoid radii and beam lengths) to the model State,
        then realize to Position.
        """
        mc = cache.mc
        body_scales = values['body_scales']
        mc.set_scaled_mobilizer_frame_positions(state, body_scales)
        context.marker_term.apply_state(body_scales, values['marker_offsets'])
        context.frame_term.apply_state(body_scales, values['frame_offsets'])
        mc.set_ellipsoid_radii_from_scales(state, values['ellipsoid_radii_scales'])
        mc.set_beam_length_from_scales(state, values['beam_length_scales'])

        super()._apply_state(cache, state, context, values)
