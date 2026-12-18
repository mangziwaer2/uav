"""Read-only evaluator audit: link threshold and illustrative retreat margin."""
import math
from pathlib import Path
import numpy as np
from .io import ROOT,read,write,digest,utc


def gaussian_warning_buffer(sigma=5.,peak_margin_db=3.,warning_margin_db=-10.):
    """One static Gaussian-power source, negligible background; illustration."""
    scale=2.*math.log(10.)/10.
    lost=sigma*math.sqrt(scale*peak_margin_db)
    warning=sigma*math.sqrt(scale*(peak_margin_db-warning_margin_db))
    return warning-lost


def retreat_budget(speed,acceleration=5.,sample_interval_s=1.,reaction_s=0.):
    # Reaction is supplied explicitly: CPU latency must not silently disappear.
    return dict(speed_mps=speed,sample_gap_travel_m=speed*sample_interval_s,
        braking_time_s=speed/acceleration,braking_distance_m=speed**2/(2*acceleration),
        reaction_distance_m=speed*reaction_s,
        required_static_buffer_m=speed*(sample_interval_s+reaction_s)+speed**2/(2*acceleration))


def audit(folder,out):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from .scenarios import LocalWorld
    folder=Path(folder).resolve();out=Path(out).resolve();registration=read(folder/'registration.json')
    seed=registration['contract']['seed']
    if seed in (701,709,1601,1607,1609,1613,1619,1621):raise ValueError('sealed scene is excluded')
    if registration['implementation']['src/uav_em/scenarios.py']!=digest((ROOT/'src/uav_em/scenarios.py').read_bytes()):
        raise ValueError('saved evaluator version differs; use its frozen source separately')
    out.mkdir(parents=True,exist_ok=False)
    inputs=[folder/'registration.json',folder/'private_scenarios.json',
        folder/'flights/single_numeric.json',folder/'flights/dual_numeric.json']
    write(out/'registration.json',dict(contract=dict(schema='uav.saved_link_audit.v1',utc=utc(),source=str(folder),
        new_scenes=0,new_flights=0,model_calls=0,training=False,
        scope='private evaluator at saved executed XY/time only; no planner inputs or counterfactual safety claim'),
        inputs={str(p):dict(bytes=p.stat().st_size,sha256=digest(p.read_bytes())) for p in inputs}))
    spec=next(iter(read(folder/'private_scenarios.json').values()));world=LocalWorld(spec)
    fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained');rows=[]
    for ax,arm in zip(axes,('single_numeric','dual_numeric')):
        record=read(folder/'flights'/(arm+'.json'))
        for platform,key,label,color in (('M','main_xy','Main','goldenrod'),('S','scout_xy','Scout','teal')):
            frames=[f for f in record['frames'] if f.get(key) is not None]
            if not frames:continue
            times=np.array([f['t'] for f in frames]);margin=np.array([world.truth(f[key],f['t'])-record['derived_loss_dbm'] for f in frames])
            obs=[r for r in record['observations'] if r['platform']==platform]
            ax.plot(times,margin,label=label+' evaluator at saved executed positions',color=color)
            ax.scatter([r['sample_time_s'] for r in obs],[r['margin_db'] for r in obs],s=10,color=color,alpha=.55,label=label+' noisy samples')
            measured=next((r for r in obs if r['margin_db']>=-10.),None)
            terminal=record['metrics']['T'] if platform=='M' else record['metrics']['total_elapsed_s']
            rows.append(dict(arm=arm,platform=platform,first_measured_margin_above_minus10=measured,
                actual_link_lost=record['metrics']['link_lost' if platform=='M' else 'scout_link_lost'],
                terminal_s=terminal,time_after_first_minus10_measurement_s=None if measured is None else terminal-measured['sample_time_s'],
                note='terminal is not always loss; warning threshold here is illustrative, actual GP warnings recorded separately'))
        ax.axhline(0.,color='red',linestyle='--',label='Fixed SINR outage boundary')
        ax.axhline(-10.,color='orange',linestyle=':',label='Illustrative early retreat margin')
        ax.set(title=arm,xlabel='Executed simulation time [s]',ylabel='Interference margin [dB], higher is worse',ylim=(-38,6));ax.grid(alpha=.25);ax.legend(fontsize=8,loc='upper left')
    fig.suptitle('Saved flight audit: continuous synthetic field, discrete sensing and hard service threshold')
    fig.savefig(out/'link_margin_and_samples.png',dpi=170);fig.savefig(out/'link_margin_and_samples.pdf');plt.close(fig)
    width=gaussian_warning_buffer();budgets=[retreat_budget(v) for v in (3.,4.,5.,8.)]
    write(out/'results.json',dict(saved_flights=rows,static_illustration=dict(sigma_m=5.,peak_margin_db=3.,
        warning_margin_db=-10.,outage_margin_db=0.,warning_to_outage_distance_m=width,
        constant_speed_time_at_8mps_s=width/8.,budgets=budgets,
        limitations='single static source; negligible background; illustrates scale, not guarantee for moving multi-source scenes')))
    (out/'README.md').write_text('\n'.join([
        '# 链路裕量与退避余量审计','',
        f'只读来源：{folder.name}；没有新场/新飞行，不改原记录。',
        '现模型只定义固定服务链路SINR，干扰功率连续，但第一次SINR越阈即终止；没有机间链路/GNSS的分频模型、丢包状态机或断连后运动。',
        '图中真值仅在保存的已执行位置/时刻计算，散点是实际读数；不是把真值送给控制器。',
        f'单静态高斯示例：sigma=5m、峰值比失联阈值高3dB，-10dB预警到失联的空间带约{width:.2f}m；8m/s下约{width/8.:.2f}s。',
        '8m/s、5m/s²加速度、1Hz点测：最坏采样间隔推进8m，再制动6.4m。仅在当前点触发固定-10dB门槛可能已经太晚。',
        '这不代表真实电磁场必然陡峭：当前局部高斯宽度、动态幅度、固定期望信号和硬首次越阈均未按硬件/城市传播实测标定。',
        '不能通过平滑私有真值、放宽失联阈值或失联后继续记成功修复；应先验证提前预警、限速和真实后退前缀。',
        '原路径曾经可飞不保证动态场里现在仍可飞。返航依赖可用导航/相对定位与机载执行；仅知道主机最后坐标或限制半径不产生定位能力。',
        '详细通信/GNSS/圆弧僚机合同见 docs/wingman_arc_and_link_assumptions.md。','']) )
    for p in inputs:
        expected=read(out/'registration.json')['inputs'][str(p)]
        if digest(p.read_bytes())!=expected['sha256']:raise RuntimeError('audit modified source flight')
    return out
