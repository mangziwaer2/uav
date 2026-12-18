"""Three-dimensional city and changing-risk flight replay from recorded A* actions."""
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from .io import atomic,digest,read,utc,write
from .voxel_city import DynamicRisk
from .dynamic_city_astar import VOXEL_M


def building_boxes(occupancy):
    """Lossless rectangular partition of equal-height grounded voxel columns."""
    heights = occupancy.sum(axis=2).astype(int)
    used = np.zeros(heights.shape,dtype=bool)
    boxes = []
    for x in range(heights.shape[0]):
        for y in range(heights.shape[1]):
            height = heights[x,y]
            if height==0 or used[x,y]:continue
            end_y = y+1
            while end_y<heights.shape[1] and heights[x,end_y]==height and not used[x,end_y]:
                end_y += 1
            end_x = x+1
            while end_x<heights.shape[0] and np.all(heights[end_x,y:end_y]==height) and not used[end_x,y:end_y].any():
                end_x += 1
            used[x:end_x,y:end_y] = True
            boxes.append((x,y,end_x-x,end_y-y,int(height)))
    return boxes,heights


def building_mesh(boxes):
    faces,colors = [],[]
    for x,y,width,depth,height in boxes:
        x0,y0,x1,y1,z = np.array([x,y,x+width,y+depth,height],float)*VOXEL_M
        vertices = [(x0,y0,0),(x1,y0,0),(x1,y1,0),(x0,y1,0),
                    (x0,y0,z),(x1,y0,z),(x1,y1,z),(x0,y1,z)]
        for side,indices in enumerate(((4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))):
            faces.append([vertices[i] for i in indices])
            shade = .44 + .09*(side==0) + .18*height/24
            colors.append((shade*.82,shade*.94,shade, .86))
    return faces,colors


def physical(points):
    return (np.asarray(points,float)+.5)*VOXEL_M


def _draw_city(ax,field,faces,colors,shape):
    projection = field.max(axis=2)
    xs,ys = np.meshgrid((np.arange(shape[0])+.5)*VOXEL_M,
                        (np.arange(shape[1])+.5)*VOXEL_M,indexing='ij')
    ax.plot_surface(xs,ys,np.full(xs.shape,.1),facecolors=plt.colormaps['turbo'](projection),
                    rstride=2,cstride=2,shade=False,antialiased=False,alpha=.95)
    ax.add_collection3d(Poly3DCollection(faces,facecolors=colors,edgecolors=(.94,.96,.98,.40),linewidths=.2))
    ax.set(xlim=(0,shape[0]*VOXEL_M),ylim=(0,shape[1]*VOXEL_M),zlim=(0,shape[2]*VOXEL_M),
           xlabel='x (m)',ylabel='y (m)',zlabel='z (m)')
    ax.set_box_aspect((shape[0],shape[1],shape[2]*1.7))
    ax.view_init(elev=32,azim=-57)
    ax.set_title('3D city | ground colors show maximum risk over height',fontsize=10,pad=8)
    ax.xaxis.pane.set_facecolor((.96,.97,.98,1))
    ax.yaxis.pane.set_facecolor((.96,.97,.98,1))
    ax.zaxis.pane.set_facecolor((.96,.97,.98,1))
    ax.tick_params(labelsize=8)


def frame(occupancy,world,flight,index,faces,colors,heights):
    row = flight['trajectory'][index]
    t = row['time_s']
    field = world.field(t)
    path = np.array([r['voxel'] for r in flight['trajectory'][:index+1]])
    actual = physical(path)
    altitude_index = int(path[-1,2])
    plans = [p for p in flight['plans'] if p['step']<=index and p.get('success')]
    active = plans[-1] if plans else None
    suffix = np.empty((0,3))
    if active and index<flight['steps']:
        elapsed = index-active['step']
        suffix = physical(active['path'][elapsed:])
    start = physical(flight['trajectory'][0]['voxel'])
    goal = physical(flight['plans'][0]['path'][-1]) if flight['plans'][0].get('success') else actual[-1]
    fig = plt.figure(figsize=(14,6.8),dpi=100,facecolor='white')
    layout = fig.add_gridspec(1,2,width_ratios=(1.36,1),left=.015,right=.92,bottom=.16,top=.82,wspace=.10)
    city = fig.add_subplot(layout[0],projection='3d')
    _draw_city(city,field,faces,colors,occupancy.shape)
    if len(suffix):city.plot(*suffix.T,color='#ffbd2e',linestyle='--',linewidth=1.7,zorder=11)
    city.plot(*actual.T,color='#00e5ff',linewidth=3,zorder=12)
    city.scatter(*start,color='#20be71',marker='o',s=50,edgecolors='black',depthshade=False,zorder=14)
    city.scatter(*goal,color='#f238b0',marker='*',s=140,edgecolors='black',depthshade=False,zorder=14)
    city.scatter(*actual[-1],color='#fff36b',marker='^',s=85,edgecolors='black',linewidths=1.3,depthshade=False,zorder=15)
    top = fig.add_subplot(layout[1])
    top.imshow(field[:,:,altitude_index].T,origin='lower',extent=(0,occupancy.shape[0]*VOXEL_M,0,occupancy.shape[1]*VOXEL_M),
               cmap='turbo',vmin=0,vmax=1,interpolation='bilinear')
    solid = np.ma.masked_where(occupancy[:,:,altitude_index].T==0,np.ones(occupancy.shape[:2]).T)
    top.imshow(solid,origin='lower',extent=(0,occupancy.shape[0]*VOXEL_M,0,occupancy.shape[1]*VOXEL_M),
               cmap=matplotlib.colors.ListedColormap(['#aeb8c1']),vmin=0,vmax=1,interpolation='nearest')
    footprint = heights.T>0
    top.contour((np.arange(occupancy.shape[0])+.5)*VOXEL_M,(np.arange(occupancy.shape[1])+.5)*VOXEL_M,
                footprint.astype(float),levels=[.5],colors=['#5d6670'],linewidths=.35,alpha=.65)
    if len(suffix):top.plot(suffix[:,0],suffix[:,1],color='#ffbd2e',linestyle='--',linewidth=1.8)
    line = top.plot(actual[:,0],actual[:,1],color='#00e5ff',linewidth=2.5)[0]
    line.set_path_effects([effects.Stroke(linewidth=4,foreground='#102738'),effects.Normal()])
    top.scatter(*start[:2],c='#20be71',marker='o',s=60,edgecolors='black',zorder=8)
    top.scatter(*goal[:2],c='#f238b0',marker='*',s=140,edgecolors='black',zorder=8)
    top.scatter(*actual[-1,:2],c='#fff36b',marker='^',s=80,edgecolors='black',zorder=9)
    top.set(xlabel='x (m)',ylabel='y (m)',xlim=(0,occupancy.shape[0]*VOXEL_M),ylim=(0,occupancy.shape[1]*VOXEL_M))
    top.set_title(f'Current-altitude risk slice | z={actual[-1,2]:.1f} m',fontsize=10)
    top.tick_params(labelsize=8)
    status = 'arrived' if index==flight['steps'] and flight['success'] else ('flying' if index<flight['steps'] else 'stopped')
    fig.suptitle(f'Traditional A* in a known time-varying urban risk field | t={t:.0f} s | {status}\n'
                 f'Executed distance {index*VOXEL_M:.0f} m | current risk {row["risk"]:.3f} | '
                 f'global-snapshot replan every 10 s',fontsize=12,y=.97)
    colorbar = fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='turbo'),cax=fig.add_axes([.945,.22,.012,.54]))
    colorbar.set_label('Normalized electromagnetic risk',fontsize=9)
    fig.text(.5,.065,'Cyan: executed 3D route | dashed amber: last adopted route suffix | green: start | magenta star: goal | yellow: UAV',ha='center',fontsize=9)
    fig.text(.5,.025,'Gray blocks are buildings. The 2D trace projects different flight altitudes; gray fill marks obstacles at the current slice.',ha='center',fontsize=8,color='#535e69')
    return fig


def _image(fig):
    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy())
    plt.close(fig)
    return image


def _snapshots(out,world,flight,occupancy):
    indices = [0,flight['steps']//2,flight['steps']]
    fig,axes = plt.subplots(1,3,figsize=(12.6,4.3))
    goal = physical(flight['plans'][0]['path'][-1])
    for ax,index in zip(axes,indices):
        row = flight['trajectory'][index]
        projection = world.field(row['time_s']).max(axis=2)
        artist = ax.imshow(projection.T,origin='lower',extent=(0,480,0,480),cmap='turbo',vmin=0,vmax=1,interpolation='bilinear')
        height = occupancy.sum(axis=2)
        ax.contour((np.arange(96)+.5)*VOXEL_M,(np.arange(96)+.5)*VOXEL_M,(height.T>0).astype(float),
                   levels=[.5],colors='#4d5661',linewidths=.4)
        route = physical([r['voxel'] for r in flight['trajectory'][:index+1]])
        ax.plot(route[:,0],route[:,1],color='white',linewidth=1.6)
        ax.scatter(*route[-1,:2],marker='^',s=55,c='#fff36b',edgecolors='black',zorder=5)
        ax.scatter(*goal[:2],marker='*',s=95,c='#f238b0',edgecolors='black')
        ax.set(title=f't={row["time_s"]:.0f}s',xlabel='x (m)',ylabel='y (m)')
    fig.suptitle('Same city and fixed color scale | moving and varying Gaussian risk components',fontsize=12)
    fig.subplots_adjust(left=.055,right=.91,bottom=.16,top=.81,wspace=.25)
    fig.colorbar(artist,cax=fig.add_axes([.94,.24,.012,.49]),label='Maximum risk over height')
    fig.savefig(out/'risk_evolution.png',dpi=150);plt.close(fig)
    fig,axes = plt.subplots(2,1,figsize=(10,5.4),sharex=True)
    rows = flight['trajectory']
    times = [r['time_s'] for r in rows]
    axes[0].plot(times,[r['risk'] for r in rows],color='#c44728',label='Risk at executed position and time')
    axes[0].set(ylabel='Normalized risk',ylim=(0,1))
    axes[1].plot(times,physical([r['voxel'] for r in rows])[:,2],color='#23669b',label='Executed altitude')
    axes[1].set(xlabel='Simulation time (s)',ylabel='Altitude (m)')
    for ax in axes:
        for p in flight['plans']:ax.axvline(p['time_s'],color='#657482',alpha=.12,linewidth=.7)
        ax.grid(alpha=.18);ax.legend(fontsize=8)
    fig.suptitle('Saved flight telemetry | vertical lines mark A* replans')
    fig.tight_layout();fig.savefig(out/'flight_telemetry.png',dpi=150);plt.close(fig)


def deliver(folder):
    out = Path(folder)
    began = time.monotonic()
    flight = read(out/'flight.json')
    with np.load(out/'scene.npz') as scene:occupancy=scene['occupancy']
    model = read(out/'risk_model.json')
    world = DynamicRisk(model['shape'],model['components'],model['schedules'],model['scale'])
    boxes,heights = building_boxes(occupancy)
    faces,colors = building_mesh(boxes)
    frames = []
    indices = sorted(set(range(0,flight['steps']+1,2))|{flight['steps']})
    for index in indices:
        if time.monotonic()-began>600:raise TimeoutError('registered render budget reached')
        fig = frame(occupancy,world,flight,index,faces,colors,heights)
        image = _image(fig)
        frames.append(image)
        if index==0:image.save(out/'city_initial.png')
        if index==flight['steps']:image.save(out/'city_final_trajectory.png')
        if index%20==0:print(f'Render: step {index}/{flight["steps"]}',flush=True)
    frames[0].save(out/'astar_dynamic_city.gif',save_all=True,append_images=frames[1:],duration=[120]*(len(frames)-1)+[2200],loop=0)
    with Image.open(out/'astar_dynamic_city.gif') as gif:
        for index in range(gif.n_frames):gif.seek(index);gif.load()
        assert gif.n_frames==len(frames)
    _snapshots(out,world,flight,occupancy)
    summary = read(out/'summary.json')
    summary['rendered_building_pieces'] = len(boxes)
    summary['gif_frames'] = len(frames)
    summary['render_seconds'] = time.monotonic()-began
    atomic(out/'summary.json',summary)
    report(out,summary)
    write(out/'render_verification.json',dict(frames_decoded=len(frames),buildings_rendered_from_occupancy=True,
          frames_come_from_executed_trajectory=True,fixed_risk_color_scale=[0,1],utc=utc()))
    write(out/'completed.json',dict(utc=utc(),files={str(p.relative_to(out)):digest(p.read_bytes())
                                                for p in out.rglob('*') if p.is_file()}))


def report(out,summary):
    lines=['# 传统A*与时变城市电磁风险场','',
           '复用Transformer论文S1的密集城市几何生成和传统A*；动态扩展使原高斯风险区域的位置和强度连续随时间变化。一个固定城区，未运行LLM、Guided A*或训练。',
           '', '[主飞行回放](astar_dynamic_city.gif) · [城市与最终轨迹](city_final_trajectory.png) · [起飞画面](city_initial.png)',
           '', '[起中末动态风险](risk_evolution.png) · [沿航迹风险与高度](flight_telemetry.png)',
           '', f'到达状态：{summary["success"]}。执行{summary["steps"]}个六邻接动作，航程{summary["distance_m"]:.0f}m，仿真时间{summary["flight_seconds"]:.0f}s，A*规划{summary["planning_calls"]}次。',
           '', f'几何尺寸96×96×24，每体素5m，显示区域约480×480×120m，建筑体素占比{summary["occupied_fraction"]:.1%}。起终点物理坐标按体素中心显示。',
           '', '主回放左侧为三维楼体和当前风险的高度最大值投影，右侧为UAV当前高度的风险切片。固定色条0–1，蓝色低风险、红色高风险；灰色楼体不可进入。青线为已执行轨迹，黄黑三角为UAV，绿点起点、品红星目标，琥珀虚线是最近采用路线的未飞后缀。',
           '', '右侧轨迹是三维轨迹的二维投影，不同时间可能处于不同高度。经过某楼体二维轮廓上方不等于碰撞，逐步三维占据验证见verification.json。',
           '', '本轮是传统快照A*：每10s拿当前全局风险图重规划，实际动作按完成时刻的动态风险计费。全局变化规律已公开，但本方法仅使用当前快照。时空代价A*和LLM后续再比较。风险是论文式无量纲合成规划层，尚无实际发射机传播、SINR、失联概率或飞行动力学验证。',
           '', 't=0风险逐格等价核查作者静态生成器。时变扩展用固定初始尺度，所有帧不重新归一化；变化来自登记的源分量运动和幅度。城市与风险种子固定，无效果筛选。',
           '', '[机器汇总](summary.json) · [全部执行及规划记录](flight.json) · [动态分量/时间表](risk_model.json) · [场景与轨迹核验](verification.json)',
           '', '[独立冻结合同](frozen_source/docs/dynamic_city_astar_trial.md) · [原作者源码](author_source/src/data/grid_generator.py)',
           '', f'运行CPU数值墙钟{summary["numerical_wall_s"]:.2f}s，出图{summary["render_seconds"]:.2f}s。模型调用与GPU为0。时间和费用仅登记，当前交付重点为场景、动态变化与完整实际飞行。']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
