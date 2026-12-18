"""Replay recorded urban flights without changing their decisions or trajectories.

All methods share one risk color scale and one scene.  A GIF samples the saved
execution every four actions, includes its final state, and draws the complete
executed prefix at every displayed time.  No flight is rerun by this module.
"""
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

from .dynamic_city_replay import building_boxes, building_mesh, _image
from .io import atomic, digest, utc


FRAME_STRIDE = 4
RISK_CMAP = 'turbo'
CITY_ELEVATION = 32.
CITY_AZIMUTH = -57.
METHOD_COLORS = ['#00d5ee', '#ffb129', '#d52fa0', '#54cf6f', '#8156d8', '#e45138', '#172432']


def _physical(points, voxel_m):
    return (np.asarray(points, dtype=float) + .5) * voxel_m


def _policy(flight):
    policy = flight.get('trigger_policy')
    if isinstance(policy, str):
        return policy
    if isinstance(policy, dict):
        return str(policy.get('label', policy.get('kind', 'Recorded replanning policy')))
    # The planner's own description is preferable to an invented trigger claim.
    return str(flight.get('planner', 'Recorded planning and execution'))


def _extent(occupancy, voxel_m):
    return (0, occupancy.shape[0] * voxel_m, 0, occupancy.shape[1] * voxel_m)


def _footprints(ax, heights, voxel_m):
    mask = heights.T > 0
    if mask.any() and not mask.all():
        ax.contour((np.arange(heights.shape[0]) + .5) * voxel_m,
                   (np.arange(heights.shape[1]) + .5) * voxel_m,
                   mask.astype(float), levels=[.5], colors='#45515d',
                   linewidths=.45, alpha=.7, zorder=3)


def _reference_altitude(start, goal, shape):
    """Use the same endpoint-derived risk slice for all times and methods."""
    return int(np.clip(max(int(start[2]), int(goal[2])), 0, shape[2] - 1))


def _building_base(heights, vertical_voxels):
    """Opaque static RGBA footprint image; darker gray means a taller column.

    The complete building extent comes from occupancy over *all* heights, not
    the UAV's current altitude or the chosen risk-slice altitude.
    """
    heights = np.asarray(heights)
    shade = .83 - .30 * heights.T / max(float(vertical_voxels), 1.)
    image = np.empty(heights.T.shape + (4,), dtype=np.float64)
    image[:, :, :3] = shade[:, :, None]
    image[:, :, 3] = (heights.T > 0).astype(float)
    return image


def _opaque_colors(colors):
    result = np.asarray(colors, dtype=np.float64).reshape(-1, 4).copy()
    result[:, 3] = 1.
    return result


def _draw_fixed_top(ax, field, occupancy, heights, voxel_m, reference_altitude, building_base):
    risk = ax.imshow(field[:, :, reference_altitude].T, origin='lower',
                     extent=_extent(occupancy, voxel_m), cmap=RISK_CMAP,
                     vmin=0, vmax=1, interpolation='bilinear', zorder=1)
    risk.set_gid('fixed-height-risk')
    buildings = ax.imshow(building_base, origin='lower', extent=_extent(occupancy, voxel_m),
                          interpolation='nearest', zorder=2)
    buildings.set_gid('static-building-footprints')
    _footprints(ax, heights, voxel_m)
    return risk, buildings


def _draw_city(ax, field, faces, colors, shape, voxel_m):
    # Matplotlib's collection-depth sorting can put the ground in front of a
    # higher flight segment. Explicit layers keep the recorded route legible.
    ax.computed_zorder = False
    xs, ys = np.meshgrid((np.arange(shape[0]) + .5) * voxel_m,
                         (np.arange(shape[1]) + .5) * voxel_m, indexing='ij')
    ax.plot_surface(xs, ys, np.full(xs.shape, .1),
                    facecolors=plt.colormaps[RISK_CMAP](field.max(axis=2)),
                    rstride=2, cstride=2, shade=False, antialiased=False, alpha=.95, zorder=1)
    if len(faces):
        mesh = Poly3DCollection(faces, facecolors=_opaque_colors(colors),
                                edgecolors=(.94, .96, .98, .4), linewidths=.2, zorder=2)
        mesh.set_gid('static-city-buildings')
        ax.add_collection3d(mesh)
    ax.set(xlim=(0, shape[0] * voxel_m), ylim=(0, shape[1] * voxel_m),
           zlim=(0, shape[2] * voxel_m), xlabel='x (m)', ylabel='y (m)', zlabel='z (m)')
    ax.set_box_aspect((shape[0], shape[1], shape[2] * 1.7))
    ax.view_init(elev=CITY_ELEVATION, azim=CITY_AZIMUTH)
    ax.set_title('3D city | ground colors: maximum risk over height', fontsize=10, pad=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((.96, .97, .98, 1))
    ax.tick_params(labelsize=8)


def _active_suffix(flight, index):
    row_step = flight['trajectory'][index]['step']
    plans = [p for p in flight.get('plans', [])
             if p['step'] <= row_step and p.get('success') and p.get('path')]
    if not plans or index == len(flight['trajectory']) - 1:
        return np.empty((0, 3))
    active = plans[-1]
    elapsed = row_step - active['step']
    return np.asarray(active['path'][elapsed:], dtype=float).reshape(-1, 3)


def _frame(occupancy, world, flight, index, faces, colors, heights, start, goal, voxel_m,
           reference_altitude=None, building_base=None):
    rows = flight['trajectory']
    row = rows[index]
    t = float(row['time_s'])
    field = world.field(t)
    voxels = np.asarray([r['voxel'] for r in rows[:index + 1]])
    actual = _physical(voxels, voxel_m)
    remaining = _active_suffix(flight, index)
    suffix = _physical(remaining, voxel_m) if len(remaining) else remaining
    start_m, goal_m = _physical(start, voxel_m), _physical(goal, voxel_m)
    if reference_altitude is None:
        reference_altitude = _reference_altitude(start, goal, occupancy.shape)
    if building_base is None:
        building_base = _building_base(heights, occupancy.shape[2])
    fig = plt.figure(figsize=(14, 6.8), dpi=100, facecolor='white')
    layout = fig.add_gridspec(1, 2, width_ratios=(1.36, 1), left=.015, right=.92,
                             bottom=.16, top=.81, wspace=.10)
    city = fig.add_subplot(layout[0], projection='3d')
    _draw_city(city, field, faces, colors, occupancy.shape, voxel_m)
    if len(suffix):
        city.plot(*suffix.T, color='#ffbd2e', linestyle='--', linewidth=1.7, zorder=11)
    city.plot(*actual.T, color='#00e5ff', linewidth=3, zorder=12)
    city.scatter(*start_m, color='#20be71', marker='o', s=50, edgecolors='black', depthshade=False, zorder=14)
    city.scatter(*goal_m, color='#f238b0', marker='*', s=140, edgecolors='black', depthshade=False, zorder=14)
    city.scatter(*actual[-1], color='#fff36b', marker='^', s=85,
                 edgecolors='black', linewidths=1.3, depthshade=False, zorder=15)
    top = fig.add_subplot(layout[1])
    _draw_fixed_top(top, field, occupancy, heights, voxel_m, reference_altitude, building_base)
    if len(suffix):
        top.plot(suffix[:, 0], suffix[:, 1], color='#ffbd2e', linestyle='--', linewidth=1.8)
    line = top.plot(actual[:, 0], actual[:, 1], color='#00e5ff', linewidth=2.5)[0]
    line.set_path_effects([effects.Stroke(linewidth=4, foreground='#102738'), effects.Normal()])
    top.scatter(*start_m[:2], c='#20be71', marker='o', s=60, edgecolors='black', zorder=8)
    top.scatter(*goal_m[:2], c='#f238b0', marker='*', s=140, edgecolors='black', zorder=8)
    top.scatter(*actual[-1, :2], c='#fff36b', marker='^', s=80, edgecolors='black', zorder=9)
    top.set(xlabel='x (m)', ylabel='y (m)', xlim=(0, occupancy.shape[0] * voxel_m),
            ylim=(0, occupancy.shape[1] * voxel_m))
    reference_m = (reference_altitude + .5) * voxel_m
    top.set_title(f'Fixed risk slice z={reference_m:.1f} m | UAV z={actual[-1, 2]:.1f} m', fontsize=10)
    top.tick_params(labelsize=8)
    moving = getattr(world, 'source', None)
    if isinstance(moving, dict) and 'velocity_voxels_s' in moving:
        center0 = np.asarray(moving['center0'], dtype=float)
        velocity = np.asarray(moving['velocity_voxels_s'], dtype=float)
        center = center0 + velocity * t
        center_m = _physical(center, voxel_m)
        end_time = float(rows[-1]['time_s'])
        track = _physical(np.array([center0, center0 + velocity * end_time]), voxel_m)
        city.plot(*track.T, color='#c83333', linestyle=':', linewidth=1.3, zorder=10)
        top.plot(track[:, 0], track[:, 1], color='#c83333', linestyle=':', linewidth=1.3)
        if np.all(center >= 0) and np.all(center <= np.asarray(occupancy.shape) - 1):
            city.scatter(*center_m, color='#e52828', marker='x', s=55, linewidths=2,
                         depthshade=False, zorder=16)
            top.scatter(*center_m[:2], c='#e52828', marker='x', s=55, linewidths=2, zorder=10)
        top.text(.02, .02, 'Red x: moving source; dotted red: fixed source track',
                 transform=top.transAxes, fontsize=7, color='#842020',
                 bbox=dict(facecolor='white', alpha=.8, edgecolor='none'))
    terminal = index == len(rows) - 1
    status = ('arrived' if flight.get('success') else 'stopped') if terminal else 'flying'
    distance = float(np.linalg.norm(np.diff(actual, axis=0), axis=1).sum())
    calls = sum(p['step'] <= row['step'] for p in flight.get('searches', flight.get('plans', [])))
    label = flight.get('label', flight.get('method', 'Recorded method'))
    fig.suptitle(f'{label} | t={t:.0f} s | {status}\n'
                 f'Executed {distance:.0f} m | J={row.get("cumulative_cost", 0.):.2f} | '
                 f'current risk {row["risk"]:.3f} | search calls {calls}\n'
                 f'{_policy(flight)}', fontsize=11, y=.975)
    colorbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=RISK_CMAP),
                            cax=fig.add_axes([.945, .22, .012, .54]))
    colorbar.set_label('Normalized electromagnetic planning risk', fontsize=9)
    fig.text(.5, .076, 'Cyan: executed route | dashed amber: adopted route suffix | '
             'green: start | magenta star: goal | yellow: UAV', ha='center', fontsize=9)
    note = 'Gray: all building footprints, fixed (darker=taller). The 2D trace projects a 3D route; risk is at a fixed height.'
    if terminal and not flight.get('success'):
        note = f'Stopped: {flight.get("failure_reason", "unspecified failure")}. ' + note
    fig.text(.5, .046, note, ha='center', fontsize=8, color='#535e69')
    fig.text(.5, .018, 'Buildings and camera stay fixed. GIF repeats this same recorded flight: '
             'after the final hold, time resets to 0.', ha='center', fontsize=8, color='#535e69')
    if flight.get('information_mode', '').startswith('recent_four'):
        latest = max([0] + [p['sample_time_s'] for p in flight.get('publications', [])
                            if p['sample_time_s'] <= row['step']])
        wait = float(flight.get('request_envelope_s', 0.))
        fig.text(.5, .12, f'Last published map t={latest}s | forecast: 15s then hold | '
                 f'LLM calls={flight.get("llm_calls", 0)} | request envelope={wait:.2f}s | '
                 'displayed field/source: evaluation truth', ha='center', fontsize=8, color='#535e69')
    return fig


def _risk_evolution(out, occupancy, world, flights, heights, voxel_m):
    end = max(float(f['trajectory'][-1]['time_s']) for f in flights.values())
    times = np.linspace(0., end, 4)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.1))
    for ax, t in zip(axes, times):
        artist = ax.imshow(world.field(float(t)).max(axis=2).T, origin='lower',
                           extent=_extent(occupancy, voxel_m), cmap=RISK_CMAP,
                           vmin=0, vmax=1, interpolation='bilinear')
        _footprints(ax, heights, voxel_m)
        ax.set(title=f't={t:.0f} s', xlabel='x (m)', ylabel='y (m)')
        ax.tick_params(labelsize=8)
    fig.suptitle('Shared slow dynamic risk | fixed scale | movement, strength, width and activity may vary', fontsize=12)
    fig.subplots_adjust(left=.045, right=.92, bottom=.18, top=.81, wspace=.28)
    fig.colorbar(artist, cax=fig.add_axes([.945, .24, .012, .49]), label='Maximum risk over height')
    fig.savefig(out / 'risk_evolution_slow.png', dpi=150)
    plt.close(fig)


def _paths(out, occupancy, world, flights, faces, colors, heights, start, goal, voxel_m):
    fig = plt.figure(figsize=(15, 7.7))
    layout = fig.add_gridspec(1, 2, width_ratios=(1.1, 1), left=.02, right=.92,
                             bottom=.25, top=.85, wspace=.17)
    city = fig.add_subplot(layout[0], projection='3d')
    field = world.field(0.)
    _draw_city(city, field, faces, colors, occupancy.shape, voxel_m)
    top = fig.add_subplot(layout[1])
    _draw_fixed_top(top, field, occupancy, heights, voxel_m,
                    _reference_altitude(start, goal, occupancy.shape), _building_base(heights, occupancy.shape[2]))
    for i, (method, flight) in enumerate(flights.items()):
        points = _physical([r['voxel'] for r in flight['trajectory']], voxel_m)
        color = METHOD_COLORS[i % len(METHOD_COLORS)]
        status = 'arrived' if flight.get('success') else 'FAILED prefix'
        label = (f'{flight.get("label", method)} | {status} | '
                 f'J={flight["path_cost"]:.2f} | calls={flight["planning_calls"]}')
        city.plot(*points.T, color=color, linewidth=2.1, zorder=12)
        line = top.plot(points[:, 0], points[:, 1], color=color, linewidth=2.0, label=label)[0]
        line.set_path_effects([effects.Stroke(linewidth=3.4, foreground='#263441'), effects.Normal()])
        if not flight.get('success'):
            city.scatter(*points[-1], marker='x', color=color, s=45, zorder=14)
            top.scatter(*points[-1, :2], marker='x', color=color, s=45, zorder=8)
    start_m, goal_m = _physical(start, voxel_m), _physical(goal, voxel_m)
    for ax in (city, top):
        dimensions = 3 if ax is city else 2
        ax.scatter(*start_m[:dimensions], c='#20be71', marker='o', s=60, edgecolors='black', zorder=14)
        ax.scatter(*goal_m[:dimensions], c='#f238b0', marker='*', s=140, edgecolors='black', zorder=14)
    top.set(xlabel='x (m)', ylabel='y (m)', xlim=(0, occupancy.shape[0] * voxel_m),
            ylim=(0, occupancy.shape[1] * voxel_m), title='Executed trajectories projected to x-y')
    handles, labels = top.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .045),
               fontsize=9, ncol=1, frameon=False)
    fig.suptitle('Same city, start, goal and dynamic risk | complete recorded trajectories', fontsize=13)
    fig.text(.5, .015, '3D ground: t=0 maximum risk; 2D: fixed-height risk and all building footprints. '
             'Failed prefixes are not comparable to successful complete costs.', ha='center', fontsize=8, color='#535e69')
    fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=RISK_CMAP),
                 cax=fig.add_axes([.945, .33, .012, .42]), label='t=0 normalized risk')
    fig.savefig(out / 'methods_paths.png', dpi=150)
    plt.close(fig)


def _telemetry(out, flights, voxel_m):
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for i, (method, flight) in enumerate(flights.items()):
        rows = flight['trajectory']
        times = [r['time_s'] for r in rows]
        color = METHOD_COLORS[i % len(METHOD_COLORS)]
        label = flight.get('label', method)
        axes[0].plot(times, [r['risk'] for r in rows], color=color, label=label)
        axes[1].plot(times, [r.get('cumulative_cost', 0.) for r in rows], color=color)
        axes[2].plot(times, _physical([r['voxel'] for r in rows], voxel_m)[:, 2], color=color)
        for plan in flight.get('plans', []):
            axes[2].plot(plan.get('time_s', plan['step']),
                         _physical(rows[min(plan['step'], len(rows) - 1)]['voxel'], voxel_m)[2],
                         marker='|', color=color, markersize=10)
    axes[0].set(ylabel='Executed risk', ylim=(0, 1))
    axes[0].legend(fontsize=8, ncol=2)
    axes[1].set(ylabel='Cumulative J')
    axes[2].set(xlabel='Simulation time (s)', ylabel='Altitude (m)')
    for ax in axes:
        ax.grid(alpha=.18)
    fig.suptitle('Saved execution telemetry | short marks on altitude traces indicate saved plan records')
    fig.tight_layout()
    fig.savefig(out / 'methods_telemetry.png', dpi=150)
    plt.close(fig)


def _array_sha256(values):
    return digest(np.ascontiguousarray(values).tobytes())


def _mesh_vectors(faces):
    vertices = np.asarray(faces, dtype=np.float64).reshape(-1, 3)
    return np.vstack((vertices.T, np.ones(vertices.shape[0])))


def _geometry_reference(occupancy, faces, colors, building_base, reference_altitude, voxel_m):
    camera = dict(elevation=CITY_ELEVATION, azimuth=CITY_AZIMUTH,
                  xlim=[0., occupancy.shape[0] * voxel_m],
                  ylim=[0., occupancy.shape[1] * voxel_m],
                  zlim=[0., occupancy.shape[2] * voxel_m])
    return dict(occupancy_sha256=_array_sha256(occupancy),
                building_mesh_vertices_sha256=_array_sha256(_mesh_vectors(faces)),
                building_mesh_colors_sha256=_array_sha256(_opaque_colors(colors)),
                building_base_rgba_sha256=_array_sha256(building_base),
                reference_slice_index=int(reference_altitude),
                camera=camera, camera_sha256=digest(camera))


def _frame_geometry(fig, occupancy, reference_altitude):
    """Audit the actual plotted static mesh/base and the camera, not just inputs."""
    city, top = fig.axes[:2]
    meshes = [artist for artist in city.collections if artist.get_gid() == 'static-city-buildings']
    bases = [artist for artist in top.images if artist.get_gid() == 'static-building-footprints']
    if len(meshes) > 1 or len(bases) != 1:
        raise AssertionError('frame does not contain exactly one static building base')
    vectors = meshes[0]._vec if meshes else _mesh_vectors([])
    colors = meshes[0]._facecolor3d if meshes else np.empty((0, 4))
    camera = dict(elevation=float(city.elev), azimuth=float(city.azim),
                  xlim=list(city.get_xlim()), ylim=list(city.get_ylim()), zlim=list(city.get_zlim()))
    return dict(occupancy_sha256=_array_sha256(occupancy),
                building_mesh_vertices_sha256=_array_sha256(vectors),
                building_mesh_colors_sha256=_array_sha256(colors),
                building_base_rgba_sha256=_array_sha256(bases[0].get_array()),
                reference_slice_index=int(reference_altitude),
                camera=camera, camera_sha256=digest(camera))


def _verify_geometry(actual, expected):
    for key, value in expected.items():
        if actual.get(key) != value:
            raise AssertionError(f'static city geometry changed in replay frame: {key}')


def _save_gif(path, frames):
    # A single palette also prevents static gray building pixels acquiring a
    # different quantized color when risk or route colors change between frames.
    # The initial frame's fixed colorbar already contains the full risk scale.
    palette = frames[0].quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                 dither=Image.Dither.NONE)
    encoded = [snapshot.quantize(palette=palette, dither=Image.Dither.NONE) for snapshot in frames]
    palette_sha256 = digest(bytes(palette.getpalette()))
    encoded[0].save(path, save_all=True, append_images=encoded[1:],
                    duration=[240] * (len(encoded) - 1) + [2200],
                    loop=0, disposal=2, optimize=False)
    for snapshot in encoded:
        snapshot.close()
    palette.close()
    with Image.open(path) as gif:
        for index in range(gif.n_frames):
            gif.seek(index)
            gif.load()
        decoded = gif.n_frames
        loop = gif.info.get('loop')
    if decoded != len(frames):
        raise AssertionError(f'GIF frame count mismatch: {decoded} vs {len(frames)}')
    return dict(frames_decoded=decoded, shared_palette_sha256=palette_sha256, loop=loop)


def render_case(case_folder, world, flights, render_all=True):
    """Render saved ``flights`` and return artifact/frame verification metadata.

    ``render_all=False`` writes comparison figures and every final PNG but omits
    the GIFs. The caller owns experiment metrics, source freezing and manifests.
    """
    out = Path(case_folder)
    began = time.monotonic()
    with np.load(out / 'scene.npz') as scene:
        occupancy = scene['occupancy']
        start, goal = scene['start'], scene['goal']
        voxel_m = float(scene['voxel_m'])
    if not flights or any(not f.get('trajectory') for f in flights.values()):
        raise ValueError('At least one saved trajectory is required for each method')
    boxes, heights = building_boxes(occupancy)
    faces, colors = building_mesh(boxes)
    # The reusable old mesh helper emits 5 m voxels; keep this renderer generic.
    faces = np.asarray(faces) * (voxel_m / 5.)
    reference_altitude = _reference_altitude(start, goal, occupancy.shape)
    building_base = _building_base(heights, occupancy.shape[2])
    static_reference = _geometry_reference(occupancy, faces, colors, building_base, reference_altitude, voxel_m)
    _risk_evolution(out, occupancy, world, flights, heights, voxel_m)
    _paths(out, occupancy, world, flights, faces, colors, heights, start, goal, voxel_m)
    _telemetry(out, flights, voxel_m)
    rendered = {}
    stems = set()
    for method, flight in flights.items():
        stem = re.sub(r'[^a-zA-Z0-9_.-]+', '_', str(method)).strip('._')
        if not stem or stem in stems:
            raise ValueError(f'Invalid or colliding method artifact name: {method!r}')
        stems.add(stem)
        last = len(flight['trajectory']) - 1
        indices = sorted(set(range(0, last + 1, FRAME_STRIDE)) | {last}) if render_all else [last]
        frames = []
        geometry_frames = []
        for index in indices:
            fig = _frame(occupancy, world, flight, index, faces, colors, heights,
                         start, goal, voxel_m, reference_altitude, building_base)
            geometry = _frame_geometry(fig, occupancy, reference_altitude)
            _verify_geometry(geometry, static_reference)
            geometry_frames.append(dict(trajectory_index=index,
                                        time_s=float(flight['trajectory'][index]['time_s']), **geometry))
            snapshot = _image(fig)
            frames.append(snapshot)
            if index == 0:
                snapshot.save(out / f'{stem}_initial.png')
            if index == last:
                snapshot.save(out / f'{stem}_final.png')
        record = dict(final_png=f'{stem}_final.png', saved_execution_steps=last,
                      success=bool(flight.get('success')), displayed_indices=indices,
                      static_geometry_frames=geometry_frames,
                      final_frame_trajectory_index=last,
                      final_frame_time_s=float(flight['trajectory'][-1]['time_s']))
        if render_all:
            target = out / f'{stem}.gif'
            gif_verification = _save_gif(target, frames)
            record.update(gif=f'{stem}.gif', **gif_verification)
        for snapshot in frames:
            snapshot.close()
        rendered[method] = record
        print(f'Rendered {method}: {len(indices)} saved execution frames', flush=True)
    result = dict(schema='uav.city_method_comparison.render.v2', utc=utc(),
                  rendered_building_pieces=len(boxes), fixed_risk_color_scale=[0, 1],
                  static_geometry=static_reference, static_geometry_verified_every_frame=True,
                  building_footprint_columns=int(np.count_nonzero(heights)),
                  building_background='complete fixed footprint; gray shade encodes static height',
                  risk_slice='fixed maximum endpoint altitude index, same for all methods and frames',
                  risk_slice_height_m=float((reference_altitude + .5) * voxel_m),
                  fixed_camera=True, building_material_opaque=True, gif_shared_palette=True,
                  gif_loop='infinite repeat of the same saved flight; final 2200 ms hold then t resets to 0',
                  complete_executed_trajectory_in_final_frame=True,
                  frame_stride_actions=FRAME_STRIDE, risk_is_normalized_planning_layer=True,
                  render_all=bool(render_all), methods=rendered,
                  render_seconds=time.monotonic() - began)
    atomic(out / 'render_verification.json', result)
    return result
