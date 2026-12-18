"""Chinese postprocessing for the six completed fixed-city classical flights.

This module never plans or changes recorded inputs/trajectories.  Numerical
groups=6 and completed rendering are required before evidence is read.  Outputs
are exclusively created.  Risk and flight audits reuse independent formula
helpers, not the experiment runner's verifier or search functions.
"""
from copy import deepcopy
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .city_comparison_audit import _Checks, _read, _sha
from .city_paper_audit import (_PaperRisk, _flight, _original_components,
                               _original_geometry)
from .voxel_city import author_modules


METHODS = ("author_periodic", "author_event", "strong_event")
NAMES = {"author_periodic": "传统A*，每10秒重规划", "author_event": "传统A*，余程事件触发",
         "strong_event": "强下界A*，余程事件触发"}
TIMES = (0., 60., 120., 160.)


def _write_new(path, value):
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False).encode())


def _text_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(value)


def _source_profile(schedules):
    result = deepcopy(schedules)
    for settings in result:
        settings["displacement"] = (1.5 * np.asarray(settings["displacement"], dtype=float)).tolist()
        for key in ("motion_period_s", "amplitude_period_s", "radius_period_s"):
            settings[key] = 300. + (settings[key] - 600.) * 180. / 300.
        settings["amplitude_fraction"], settings["radius_fraction"] = .30, .15
    return result


def _raw_profile_parameters(risk, times):
    times = np.asarray(times, dtype=float)
    displacement, radius_ratio, amplitude_ratio = [], [], []
    for component, settings in zip(risk.components, risk.schedules):
        centers, radii, amplitudes = risk.parameters(component, settings, times)
        displacement.append(np.linalg.norm(centers - np.asarray(component["center"]), axis=-1) * 5.)
        radius_ratio.append(radii / component["radius"])
        amplitude_ratio.append(amplitudes / component["intensity"])
    return np.array(displacement), np.array(amplitude_ratio), np.array(radius_ratio)


def _profile_figures(folder, old, new, occupancy):
    """All images keep the same physical extent, risk scale, and axis limits."""
    fields = [[world.field((0, 0, 0), t, False) for t in TIMES] for world in (old, new)]
    stats = []
    for label, volumes in zip(("original_v1", "bounded_visible_v2"), fields):
        base = volumes[0]
        for t, volume in zip(TIMES, volumes):
            change = abs(volume - base)
            stats.append(dict(profile=label, time_s=t,
                              risk_max=float(volume.max()), risk_mean=float(volume.mean()),
                              saturation_fraction=float(np.mean(volume >= 1.)),
                              zero_fraction=float(np.mean(volume == 0.)),
                              absolute_change_max_from_t0=float(change.max()),
                              absolute_change_mean_from_t0=float(change.mean()),
                              risk_ge_0_2_fraction=float(np.mean(volume >= .2)),
                              risk_ge_0_8_fraction=float(np.mean(volume >= .8))))
    comparisons = [dict(time_s=t, max_abs_v2_minus_v1=float(abs(b - a).max()),
                        mean_abs_v2_minus_v1=float(abs(b - a).mean()))
                   for t, a, b in zip(TIMES, fields[0], fields[1])]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), sharex=True, sharey=True)
    extent = [0, occupancy.shape[0] * 5., 0, occupancy.shape[1] * 5.]
    footprint = occupancy.any(axis=2).T
    for row, (label, volumes) in enumerate(zip(("Original dynamics v1", "Visible dynamics v2"), fields)):
        for column, (t, volume) in enumerate(zip(TIMES, volumes)):
            ax = axes[row, column]
            artist = ax.imshow(volume.max(axis=2).T, origin="lower", extent=extent,
                               cmap="turbo", vmin=0., vmax=1., interpolation="bilinear")
            if footprint.any() and not footprint.all():
                ax.contour((np.arange(occupancy.shape[0]) + .5) * 5.,
                           (np.arange(occupancy.shape[1]) + .5) * 5., footprint,
                           levels=[.5], colors="#d3d7dc", linewidths=.4, alpha=.8)
            ax.set_title(f"{label} | t={t:.0f} s", fontsize=10)
            ax.set(xlim=extent[:2], ylim=extent[2:], xlabel="x (m)")
            if column == 0: ax.set_ylabel("y (m)")
    fig.suptitle("Same initial Gaussian field and city | maximum risk over height | fixed [0,1] scale", fontsize=12)
    fig.subplots_adjust(left=.05, right=.93, bottom=.075, top=.91, hspace=.24, wspace=.14)
    fig.colorbar(artist, cax=fig.add_axes([.945, .16, .012, .66]), label="Normalized planning risk")
    fig.savefig(folder / "dynamic_profile_comparison.png", dpi=150)
    plt.close(fig)
    dense_times = np.linspace(0., 160., 161)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    palette = plt.colormaps["tab10"]
    max_center_m = 0.
    for profile_index, world in enumerate((old, new)):
        values = _raw_profile_parameters(world, dense_times)
        max_center_m = max(max_center_m, float(values[0].max()))
        for component_index in range(len(world.components)):
            color = palette(component_index % 10)
            for ax, quantities in zip(axes, values):
                ax.plot(dense_times, quantities[component_index], color=color,
                        linestyle="--" if profile_index == 0 else "-", linewidth=1.25,
                        alpha=.65 if profile_index == 0 else .95,
                        label=f"Component {component_index + 1}" if profile_index == 1 else None)
    axes[0].set(ylabel="Center displacement (m)", ylim=(-.3, max(1., max_center_m * 1.08)))
    axes[1].set(ylabel="Amplitude / initial amplitude", ylim=(.65, 1.35))
    axes[2].set(ylabel="Radius / initial radius", ylim=(.82, 1.18), xlabel="Simulation time (s)")
    for ax in axes:
        ax.set_xlim(0., 160.)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=4, fontsize=8, loc="upper left")
    fig.suptitle("Existing component parameters only | dashed: original v1 | solid: visible v2", fontsize=12)
    fig.tight_layout(rect=(0., 0., 1., .96))
    fig.savefig(folder / "dynamic_parameter_changes.png", dpi=150)
    plt.close(fig)
    return dict(times_s=list(TIMES), risk_color_scale=[0., 1.], projection="maximum over height",
                statistics_domain="all voxels, including occupied voxels", profile_statistics=stats,
                old_new_differences=comparisons,
                parameter_curve_domain_s=[0., 160.],
                parameter_curve_note="Solid and dashed share axes; initial radii and amplitudes are the same.")


def _render_audit(checks, folder, methods, occupancy_sha, flights):
    metadata = _read(folder / "render_verification.json")
    static = metadata["static_geometry"]
    checks.check(static["occupancy_sha256"] == occupancy_sha, folder.name, "render_uses_fixed_occupancy")
    checks.check(metadata["fixed_risk_color_scale"] == [0, 1], folder.name, "fixed_risk_color_scale")
    checks.check(metadata["static_geometry_verified_every_frame"] is True and metadata["fixed_camera"] is True,
                 folder.name, "renderer_static_checks_recorded")
    total_frames = 0
    for method in methods:
        where = folder.name + "/" + method + "/render"
        record = metadata["methods"][method]
        records = record["static_geometry_frames"]
        for frame in records:
            checks.check(all(frame.get(key) == value for key, value in static.items()), where, "every_frame_static_mesh_base_camera_sha")
        checks.check(records[0]["time_s"] == 0. and records[-1]["time_s"] == flights[method]["flight_seconds"], where, "initial_final_times")
        checks.check(record["saved_execution_steps"] == flights[method]["steps"], where, "complete_saved_flight_rendered")
        with Image.open(folder / record["gif"]) as gif:
            checks.check(gif.n_frames == record["frames_decoded"] == len(records), where, "gif_frame_count")
        checks.check((folder / record["final_png"]).is_file(), where, "final_png_exists")
        total_frames += len(records)
    return dict(frame_geometry_checks=total_frames, static_geometry=static)


def _table(flights):
    text = "| 方法 | 成功 | T_flight (s) | C | 航程 (m) | 搜索墙钟 (s) | 重规划次数 |\n|---|---|---:|---:|---:|---:|---:|\n"
    for method in METHODS:
        flight = flights[method]
        text += (f"| {NAMES[method]} | {'是' if flight['success'] else '否，失败前缀'} | "
                 f"{flight['flight_seconds']:.0f} | {flight['path_cost']:.4f} | {flight['distance_m']:.0f} | "
                 f"{flight['planner_runtime_s']:.4f} | {flight['planning_calls']} |\n")
    return text


def _case_readme(folder, flights, stats):
    text = ("# 同一城市、同一动态下的传统路径规划\n\n"
            "主指标是实际飞行时间 T_flight 与实际动态进入费用 C。每步为5米、1秒，"
            "所以飞行时间等于执行动作数；计算期间仿真暂停。搜索墙钟为辅助指标，"
            "另有完整规划流程耗时保存在各方法JSON中。失败只代表保存的执行前缀。\n\n" + _table(flights) + "\n"
            "场景文件与上一轮逐字节相同，建筑、起终点、初始高斯中心/基础半径σ/强度、"
            "固定归一化尺度和t=0风险保持原样。仅将原有移动、强度、半径正弦变化稍增强；"
            "未增加源、背景、障碍或新动态机制。风险是合成规划层，未校准为真实传播功率。\n\n"
            "[原/新动态同尺度对照](dynamic_profile_comparison.png) · "
            "[中心/强度/半径变化曲线](dynamic_parameter_changes.png) · "
            "[全图变化统计](dynamic_profile_statistics.json)\n\n"
            "对照图两行分别为原动态v1和本轮v2，列为0、60、120、160秒。所有图使用同一城市范围、"
            "同一[0,1]色标，显示沿高度的最大风险；建筑轮廓固定。参数曲线虚线为v1、实线为v2，"
            "颜色代表同一个高斯分量。强度和半径均除以各分量的初始值；基础σ没有整体放大。\n\n"
            "统计覆盖全部体素（包含建筑内体素），max/mean变化是相对各自t=0的绝对差；"
            "saturation_fraction是归一化后恰为1的体素比例，不是失联率或风险出现概率。\n\n")
    for method in METHODS:
        text += f"- {NAMES[method]}：[完整GIF]({method}.gif) · [末帧]({method}_final.png) · [记录]({method}.json)\n"
    text += ("\n[轨迹比较](methods_paths.png) · [沿航迹风险/累计费用/高度](methods_telemetry.png)\n\n"
             "GIF中的青线为已执行轨迹、黄虚线为已采用但未执行的后缀，灰色建筑始终固定。"
             "右侧固定高度风险切片不跟随UAV高度；二维航迹是三维路线的投影。"
             "GIF末尾停留后循环回0秒，循环播放不会生成新建筑或新航次。\n")
    _text_new(folder / "README.md", text)


def report(run_id):
    """Create report assets for a completed run ID or run-directory Path."""
    root = Path(__file__).resolve().parents[2]
    candidate = Path(run_id)
    out = candidate.resolve() if candidate.is_absolute() or candidate.exists() else root / "outputs" / candidate
    marker = _read(out / "numerical_completed.json")
    if marker.get("groups") != 6:
        raise ValueError("report requires numerical_completed.json with groups=6")
    if not (out / "render_completed.json").is_file():
        raise ValueError("report requires render_completed.json for fixed-building/GIF verification")
    targets = [out / "verify.json", out / "README.md", out / "previous_flight_replay_fix/README.md"]
    registration = _read(out / "registration.json")
    for case in registration["cases"]:
        targets.extend(out / case / filename for filename in ("README.md", "dynamic_profile_comparison.png",
                       "dynamic_parameter_changes.png", "dynamic_profile_statistics.json"))
    if any(path.exists() for path in targets):
        raise FileExistsError("report artifacts already exist; refusing overwrite")
    began = time.monotonic()
    checks = _Checks()
    checks.check(tuple(registration["methods"]) == METHODS, "registration", "three_classical_methods")
    checks.check(registration["actor_calls"] == 0 and registration["training"] is False and registration["gpu"] is False,
                 "registration", "no_llm_training_or_gpu")
    source = root / "outputs" / registration["source_run"]
    for name, expected in registration["frozen_sha256"].items():
        for label, file in (("active", root / name), ("frozen", out / "frozen_source" / name)):
            checks.check(file.is_file() and _sha(file.read_bytes()) == expected, "source/" + name, label + "_sha256")
    for name, expected in registration["source_inputs"].items():
        checks.check(_sha((root / name).read_bytes()) == expected, "input/" + name, "source_input_sha256")
    archive = root / "downloads/radio_planning_papers/li_2026_supplement_s1.zip"
    checks.check(_sha(archive.read_bytes()) == registration["author_archive_sha256"], "source", "author_archive_sha256")
    cases = []
    summaries = []
    for case in registration["cases"]:
        folder = out / case
        original_folder = source / case
        with np.load(folder / "scene.npz", allow_pickle=False) as scene:
            occupied, start, goal, saved_t0 = (scene[key].copy() for key in ("occupancy", "start", "goal", "risk_t0"))
        original_model = _read(folder / "original_risk_model.json")
        model = _read(folder / "risk_model.json")
        original, world = _PaperRisk(original_model), _PaperRisk(model)
        occupancy_sha = _sha(occupied.tobytes())
        checks.check((folder / "scene.npz").read_bytes() == (original_folder / "scene.npz").read_bytes(), case, "scene_npz_bytes_identical")
        checks.check((folder / "original_risk_model.json").read_bytes() == (original_folder / "risk_model.json").read_bytes(), case, "original_risk_model_bytes_identical")
        identity = _read(folder / "scene_identity.json")
        checks.check(identity["source_scene_sha256"] == identity["delivered_scene_sha256"] == _sha((folder / "scene.npz").read_bytes()), case, "scene_identity_sha256")
        checks.check(identity["occupancy_sha256"] == occupancy_sha == model["metadata"]["geometry_sha256"], case, "occupancy_identity_sha256")
        checks.check(model["components"] == original_model["components"] and model["scale"] == original_model["scale"], case, "components_base_sigma_and_scale_unchanged")
        checks.check(model["schedules"] == _source_profile(original_model["schedules"]), case, "only_registered_profile_transformation")
        checks.check(np.array_equal(world.field(start, 0, False), saved_t0) and np.array_equal(world.field(start, 0, False), original.field(start, 0, False)), case, "initial_risk_exact_unchanged")
        seed = original_model["metadata"]["risk_seed"]
        city_seed = original_model["metadata"]["city_seed"]
        original_city, original_start, original_goal = _original_geometry(occupied.shape, city_seed)
        checks.check(np.array_equal(occupied, original_city) and np.array_equal(start, original_start) and np.array_equal(goal, original_goal), case, "author_static_generator_unchanged")
        checks.check(model["components"] == _original_components(occupied.shape, seed, start, goal), case, "author_initial_gaussian_draws_unchanged")
        reference = author_modules()["data.interference_generator"].generate_interference_field(
            tuple(occupied.shape), np.random.default_rng(seed), start=tuple(start), goal=tuple(goal), scenario="dense", split="test")
        error = float(abs(reference - saved_t0).max())
        checks.check(error <= 1e-6, case, "author_initial_risk_equivalence", error)
        stats = _profile_figures(folder, original, world, occupied)
        stats.update(author_t0_max_error=error, occupancy_sha256=occupancy_sha,
                     source_scene_sha256=identity["source_scene_sha256"], profile="bounded_visible_v2")
        _write_new(folder / "dynamic_profile_statistics.json", stats)
        flights = {method: _read(folder / (method + ".json")) for method in METHODS}
        case_summaries = []
        for method, flight in flights.items():
            before = len(checks.failures)
            summary = _flight(checks, folder, method, flight, occupied, start, goal, world,
                              dict(waypoint_candidates=[]), [], 0., False)
            checks.check(flight["simulation_paused_while_planning"] is True, case + "/" + method, "simulation_clock_policy")
            summary["audit_ok"] = len(checks.failures) == before
            summary.update(flight_seconds=flight["flight_seconds"], path_cost=flight["path_cost"], distance_m=flight["distance_m"])
            summaries.append(summary)
            case_summaries.append(summary)
        render_stats = _render_audit(checks, folder, METHODS, occupancy_sha, flights)
        cases.append(dict(case=case, scene_bytes_identical=True, occupancy_sha256=occupancy_sha,
                          author_t0_max_error=error, flights=case_summaries, rendering=render_stats,
                          profile_statistics=stats))
        _case_readme(folder, flights, stats)
    previous = out / "previous_flight_replay_fix"
    previous_source = source / "validation"
    for name in ("scene.npz", "risk_model.json", "llm_guided.json"):
        checks.check((previous / name).read_bytes() == (previous_source / name).read_bytes(), "previous_flight_replay_fix", name + "_bytes_unchanged")
    provenance = _read(previous / "provenance.json")
    checks.check(provenance["old_flight_sha256"] == provenance["copied_flight_sha256"] == _sha((previous / "llm_guided.json").read_bytes()), "previous_flight_replay_fix", "saved_flight_sha256")
    checks.check(provenance["new_planning_or_actor_calls"] == 0, "previous_flight_replay_fix", "rerender_only")
    previous_flight = _read(previous / "llm_guided.json")
    with np.load(previous / "scene.npz", allow_pickle=False) as scene:
        previous_sha = _sha(scene["occupancy"].tobytes())
    previous_render = _render_audit(checks, previous, ["llm_guided"], previous_sha, {"llm_guided": previous_flight})
    _text_new(previous / "README.md", "# 旧飞行记录的固定底图回放修复\n\n"
        "[查看完整GIF](llm_guided.gif) · [末帧](llm_guided_final.png) · [原记录副本](llm_guided.json)\n\n"
        "这里重绘的是上一轮validation/llm_guided已保存的同一条轨迹。原scene.npz、风险模型和飞行JSON逐字节相同，"
        "使用原动态v1；没有重新规划、飞行或调用LLM。原目录和旧回放仍保留。\n\n"
        "修复仅在绘图层：建筑来自完整占据图的固定底图/三维网格，风险用固定高度切片和固定色标，"
        "相机、建筑材质及GIF调色板固定。每帧网格、底图和相机SHA在render_verification.json中核验。"
        "GIF末尾停留后从0秒重复播放，循环不是新的飞行或新增建筑。\n")
    successes = sum(summary["experiment_success"] for summary in summaries)
    checks.check(len(summaries) == marker["groups"] == 6 and successes == marker["successes"], "completion", "six_flights_and_success_count")
    verification = dict(schema="uav.city_visual_refinement.report.v1", ok=not checks.failures,
                        checks=checks.count, failures=checks.failures, cases=cases,
                        previous_flight_rerender=previous_render, source_run=registration["source_run"],
                        groups=6, successes=successes, planners_called=0, training=False, actor_calls=0,
                        evidence_modified=False, wall_s=time.monotonic() - began,
                        report_source_sha256=_sha(Path(__file__).read_bytes()),
                        limitations=["Synthetic dimensionless risk is not physical propagation validation.",
                                     "Two fixed cases do not establish statistical algorithm superiority.",
                                     "Static artist hashes are checked from renderer evidence; no hidden building state is inferred from risk colors."])
    _write_new(out / "verify.json", verification)
    text = ("# 固定城市、稍增强既有动态与回放修复\n\n"
            "本轮保持两份已保存城市场景逐字节相同，只完善原有中心移动、强度和半径的正弦变化。"
            "建筑、起终点、初始高斯组件、基础σ、固定归一化尺度与t=0风险均未改变。"
            "静态作者生成函数和初始风险已独立核验。没有增加源、背景或新变化机制。\n\n"
            "三种传统算法在每个场内使用同一动态环境，主要看实际飞行时间T_flight与实际费用C，"
            "航程和成功情况同时列出；搜索墙钟为辅助。本轮没有LLM调用、训练或GPU计算。"
            "当前快照规划没有使用未来到达时刻优化，不声称动态最优。\n\n")
    for case in registration["cases"]:
        flights = {method: _read(out / case / (method + ".json")) for method in METHODS}
        text += f"## {case}\n\n" + _table(flights) + f"\n[全部三组GIF与读图说明]({case}/README.md) · [原/新动态同尺度图]({case}/dynamic_profile_comparison.png)\n\n"
    text += ("[旧轨迹固定底图回放修复](previous_flight_replay_fix/README.md) · [独立核验](verify.json) · [机器指标表](metrics.csv)\n\n"
             f"核验共{checks.count}项，失败{len(checks.failures)}项。原场文件与占据图SHA、原组件和t=0等价、"
             "6条轨迹的到达时刻风险费用、规划冻结字段、事件规则和逐帧固定建筑SHA均纳入检查。"
             "本轮仅完善场景和可读回放；后续以已有LLM辅助决策文献调研为主线，当前不继续自动改动动态机制。\n")
    _text_new(out / "README.md", text)
    return verification
