import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image, ImageOps
from algorithms import (grayscale, threshold, otsu, winnemoller, grow,
                        mean_shift, belief_propagation, colorize)


def main():
    p = argparse.ArgumentParser(description='Бінаризація та сегментація: 6 завдань')
    p.add_argument('images', nargs='*')
    p.add_argument('--demo', action='store_true')
    p.add_argument('--output', default='results')
    p.add_argument('--show', action='store_true')
    p.add_argument('--max-size', type=int, default=256, help='0: оригінальний розмір')
    p.add_argument('--thresholds', type=float, nargs='+', default=[64,96,128,160,192])
    p.add_argument('--manual', type=float, default=128)
    p.add_argument('--interval', type=int, default=32)
    p.add_argument('--connectivity', type=int, choices=[4,8], default=4)
    p.add_argument('--sigma', type=float, default=1.)
    p.add_argument('--k', type=float, default=1.6)
    p.add_argument('--tau', type=float, default=.98)
    p.add_argument('--epsilon', type=float, default=0.)
    p.add_argument('--phi', type=float, default=20.)
    p.add_argument('--xdog-threshold', type=float, default=200)
    p.add_argument('--bins', type=int, default=12)
    p.add_argument('--bandwidth', type=float, default=40)
    p.add_argument('--merge', type=float, default=20)
    p.add_argument('--ms-iterations', type=int, default=40)
    p.add_argument('--ms-tol', type=float, default=.1)
    p.add_argument('--levels', type=float, nargs='+', default=[32,96,160,224])
    p.add_argument('--smooth', type=float, default=.15)
    p.add_argument('--bp-iterations', type=int, default=30)
    p.add_argument('--bp-tol', type=float, default=1e-4)
    p.add_argument('--damping', type=float, default=.5)
    a = p.parse_args()
    if (a.max_size<0 or not 1<=a.interval<=256 or a.ms_iterations<1 or
        a.ms_tol<=0 or a.bp_tol<=0 or any(not 0<=t<=255 for t in
        a.thresholds+[a.manual,a.xdog_threshold]+a.levels)):
        p.error('Invalid sizes, tolerances, intensities or iteration count')
    paths = list(a.images)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    if a.demo:
        y,x = np.indices((128,192))
        img = np.full((128,192,3),40.,float)
        img[(x-65)**2+(y-64)**2<32**2] = [210,170,80]
        img[(x>115)&(x<175)&(y>30)&(y<100)] = [90,180,225]
        img = np.clip(img+np.random.default_rng(7).normal(0,7,img.shape),0,255).astype('uint8')
        demo = out/'demo.png'; Image.fromarray(img).save(demo); paths.append(str(demo))
    if not paths:
        p.error('Specify image paths or --demo')
    for index,path in enumerate(paths):
        dest = out/f'{index+1:02}_{Path(path).stem}'; dest.mkdir(exist_ok=True)
        with Image.open(path) as original:
            im = ImageOps.exif_transpose(original).convert('RGB')
            original_size = im.size
            if a.max_size:
                im.thumbnail((a.max_size,a.max_size), Image.Resampling.LANCZOS)
            rgb = np.array(im)
        gray = grayscale(rgb)
        panels = []
        def save(name, array):
            Image.fromarray(array).save(dest/f'{name}.png'); panels.append((name,array))
        def labels(name, array):
            np.save(dest/f'{name}_labels.npy',array)
            save(name,colorize(array))
            counts = np.bincount(array.ravel())
            np.savetxt(dest/f'{name}_areas.csv',np.column_stack((np.arange(len(counts)),counts)),
                       fmt='%d',delimiter=',',header='segment,area_px',comments='')
        metrics = {'input':str(path),'original_size':original_size,'processed_size':im.size,
                   'parameters':vars(a), 'timings_seconds':{}}
        save('00_original',rgb); save('00_gray',gray)
        for t in a.thresholds:
            save(f'01_threshold_{t:g}',threshold(gray,t))
        chosen = threshold(gray,a.manual); save('01_manual',chosen)
        t = otsu(gray); binary = threshold(gray,t); save('02_otsu',binary)
        metrics['thresholds'] = {'manual':a.manual,'otsu':t,
            'different_pixels':int((chosen!=binary).sum()),
            'different_fraction':float((chosen!=binary).mean())}
        start = perf_counter()
        style,dog = winnemoller(gray,a.sigma,a.k,a.tau,a.epsilon,a.phi)
        save('03_xdog',style); save('03_binary',threshold(style,a.xdog_threshold))
        np.save(dest/'03_dog.npy',dog)
        metrics['timings_seconds']['xdog'] = perf_counter()-start
        start = perf_counter()
        regions = grow(gray.astype(int)//a.interval,a.connectivity)
        labels('04_growing',regions)
        metrics['growing_segments'] = int(regions.max()+1)
        metrics['timings_seconds']['growing'] = perf_counter()-start
        start = perf_counter()
        classes,info = mean_shift(rgb,a.bins,a.bandwidth,a.merge,a.ms_iterations,a.ms_tol)
        labels('05_feature_classes',classes)
        regions = grow(classes,a.connectivity); labels('05_segments',regions)
        info['connected_segments'] = int(regions.max()+1); metrics['mean_shift'] = info
        metrics['timings_seconds']['mean_shift'] = perf_counter()-start
        start = perf_counter()
        classes,info = belief_propagation(gray,a.levels,a.smooth,a.bp_iterations,a.bp_tol,a.damping)
        labels('06_bp_classes',classes)
        save('06_bp_levels',np.asarray(a.levels,dtype=np.uint8)[classes])
        regions = grow(classes,a.connectivity); labels('06_bp_segments',regions)
        info['connected_segments'] = int(regions.max()+1); metrics['bp'] = info
        metrics['timings_seconds']['bp'] = perf_counter()-start
        (dest/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
        import matplotlib
        if not a.show:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        columns = 4; rows = (len(panels)+columns-1)//columns
        fig,axes = plt.subplots(rows,columns,figsize=(16,rows*3.2),squeeze=False)
        for ax in axes.ravel(): ax.axis('off')
        for ax,(name,array) in zip(axes.ravel(),panels):
            ax.imshow(array,cmap='gray',vmin=0,vmax=255); ax.set_title(name)
        fig.tight_layout(); fig.savefig(dest/'comparison.jpg',dpi=130)
        if a.show: plt.show()
        plt.close(fig)
        print(f'{dest}: Otsu={t}, growing={metrics["growing_segments"]}, '
              f'mean shift={metrics["mean_shift"]["connected_segments"]}, BP={info["connected_segments"]}')


if __name__ == '__main__':
    main()
