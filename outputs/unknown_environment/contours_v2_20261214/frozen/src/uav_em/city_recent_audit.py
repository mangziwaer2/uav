"""Preserve end-to-end timeouts and audit saved proposals without another model call."""
import time

import numpy as np

from .city_moving_run import load
from .city_recent_maps import fees, predict
from .city_recent_run import CASES, METHODS, execute, location, report
from .io import atomic, digest, read, utc, write


def audit(run_id):
    out = location(run_id)
    for case in CASES:
        folder = out / case
        target = folder / 'llm_policy_replay.json'
        if target.exists():
            continue
        runtime = read(folder / 'actor_runtime.json')
        receipt = read(folder / 'actor_receipt.json')
        if not receipt['success'] or not runtime['output_matches_saved_raw']:
            raise ValueError('a valid saved actor response and matching runtime record are required')
        with np.load(folder / 'scene.npz') as data:
            occupancy = data['occupancy'].astype(bool)
            start, goal = tuple(map(int, data['start'])), tuple(map(int, data['goal']))
        with np.load(folder / 'preflight_frames.npz') as data:
            frames, times = data['fields'], data['times'].tolist()
        # The original request/timeout files remain the primary experiment.
        # This is a component diagnostic using a previously obtained proposal.
        reused = dict(receipt, elapsed_s=runtime['backend_task_s'])
        f = execute(occupancy, start, goal, load(folder), 'llm_operators', frames, times,
                    read(folder / 'reference.json'), read(folder / 'preflight.json'), receipt['policy'], reused)
        component_sum = f['planning_pipeline_s']
        f.update(method='llm_policy_replay', label='Saved LLM policy / numerical replay',
                 llm_calls=0, request_envelope_s=0., planning_pipeline_s=f['nonmodel_pipeline_s'],
                 reused_backend_task_s=runtime['backend_task_s'],
                 backend_plus_numeric_component_s=component_sum, diagnostic_only=True,
                 source_receipt_sha256=digest(receipt),
                 trigger_policy=dict(label='saved proposal; zero new model calls; causal map execution'))
        write(target, f)
        print(case, 'saved-policy diagnostic', f['success'], 'T', f['steps'],
              'C', f['path_cost'], 'searches', f['search_calls'], 'expanded', f['expanded_nodes'], flush=True)
    report(run_id)
    lines = ['# 请求时延核查与冻结策略回放', '',
             '主实验使用登记的 60 s 组预算，包含完整请求编排。另用同一次原答做数值回放，以核查该策略的路径行为；该回放的模型调用为 0。', '',
             '| 案例 | 完整请求包络/s | 后台任务/s | 任务外编排/s | 主实验 | 冻结策略 T/s | 实际完整 C | 搜索/扩展 | 数值流水线/s | 后台加数值片段/s |',
             '|---|---:|---:|---:|---|---:|---:|---|---:|---:|']
    checks = []
    for case in CASES:
        folder = out / case
        primary = read(folder / 'llm_operators.json')
        f = read(folder / 'llm_policy_replay.json')
        runtime = read(folder / 'actor_runtime.json')
        path = np.asarray([r['voxel'] for r in f['trajectory']], dtype=int)
        world = load(folder)
        actual = fees(world.points(path[1:], np.arange(1, len(path))))
        if abs(float(actual.sum()) - f['path_cost']) > 1e-6:
            raise AssertionError('diagnostic cost audit failed')
        checks.append(dict(case=case, diagnostic_cost_verified=True,
                           primary_failure_preserved=primary['failure_reason'],
                           actor_runtime=runtime))
        lines.append(f"| {case} | {runtime['request_envelope_s']:.3f} | {runtime['backend_task_s']:.3f} | "
                     f"{runtime['orchestration_outside_backend_s']:.3f} | {primary['failure_reason']} | "
                     f"{f['steps']} | {f['path_cost']:.6f} | {f['search_calls']}/{f['expanded_nodes']} | "
                     f"{f['nonmodel_pipeline_s']:.3f} | {f['backend_plus_numeric_component_s']:.3f} |")
        # Freeze a causal forecast then re-evaluate it using only an observation archive.
        with np.load(folder / 'preflight_frames.npz') as archive:
            prediction = predict(archive['times'], archive['fields'], 0)
        reference = read(folder / 'reference.json')['path']
        exact_prediction = prediction.route_cost(reference, 0)
        if digest(prediction.metadata()) != digest(predict(prediction.frame_times,
                np.asarray([world.field(t) for t in prediction.frame_times]), 0).metadata()):
            raise AssertionError('prediction metadata replay failed')
        checks[-1]['preflight_prediction_replayed_from_public_archive'] = True
        checks[-1]['preflight_reference_predicted_cost'] = exact_prediction
    lines += ['', '后台任务时长与首 token 时间来自本次 actor 日志。声明模型为 gpt-6.1-sol、推理档位 xhigh；后台还报告 input/output/cache token，见每例 actor_runtime.json。供应商内部推理时间与实际费用未知。完整请求包络中的额外编排包含父 agent 组装长提示、传递和收取响应，均保留在主实验账本中。', '',
              '**隔离局限**：fork_turns=none 的科学 actor 仍由平台注入项目 AGENTS.md，其中带有历史成绩和环境事实。本轮指令限制为公开包，日志显示无工具调用，输入背景已另存。本轮属于工程接通、趋势原答与时延核查，无法据此主张严格盲测的 LLM 性能优势。', '',
              '**如何读冻结策略诊断**：它使用已取得的策略按新多帧合同飞完，真实未来只计分。后台任务加数值片段是分项之和；现场端到端时延仍以原请求包络及主实验的失败记录为准。首轮未检验飞中修订、原始图像视觉输入或跨场泛化。', '',
              '[主实验表](README.md) · [开发例策略诊断 GIF](development/llm_policy_replay.gif) · [案例二策略诊断 GIF](validation/llm_policy_replay.gif) · [核查数据](latency_audit.json)']
    (out / 'LATENCY.md').write_text('\n'.join(lines) + '\n')
    atomic(out / 'latency_audit.json', dict(utc=utc(), records=checks, additional_model_calls=0))
    return out


def render(run_id):
    from .city_comparison_replay import render_case
    out = location(run_id)
    began = time.monotonic()
    for case in CASES:
        folder = out / case
        flights = {m: read(folder / (m + '.json')) for m in METHODS}
        flights['llm_policy_replay'] = read(folder / 'llm_policy_replay.json')
        render_case(folder, load(folder), flights)
    atomic(out / 'render_completed.json', dict(utc=utc(), wall_s=time.monotonic() - began,
                                               records=10, primary_records=8, diagnostic_records=2))
    return out
