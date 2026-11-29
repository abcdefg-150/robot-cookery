"""Make review videos from accepted recordings without replaying the expert."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from XPolicyLab.utils.process_data import decode_image_bit


def make_movie(native, path, label, speed=1, start=None, end=None):
    command = ['ffmpeg', '-v', 'error', '-n']
    for side in ('front', 'left', 'right'):
        if start is not None:
            command += ['-ss', str(start)]
        if end is not None:
            command += ['-t', str(end-start)]
        command += ['-i', str(native/f'sensors/cam_{side}_rgb.mp4')]
    font = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    graph = ('[0:v]setpts=PTS-STARTPTS[f];'
             '[1:v]setpts=PTS-STARTPTS,scale=320:240[l];'
             '[2:v]setpts=PTS-STARTPTS,scale=320:240[r];'
             '[l][r]vstack=inputs=2[w];[f][w]hstack=inputs=2,'
             f'setpts=PTS/{speed},fps=30,'
             'drawbox=x=0:y=0:w=960:h=26:color=black@0.8:t=fill,'
             f"drawtext=fontfile={font}:text='{label}':fontcolor=white:fontsize=14:x=8:y=5[out]")
    command += ['-filter_complex_threads', '1', '-filter_complex', graph, '-map', '[out]',
                '-an', '-c:v', 'libx264', '-threads', '2', '-preset', 'fast', '-crf', '20',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    subprocess.run(command, check=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'null', '-'], check=True)
    return {'source': str(native), 'native_start_s': start, 'native_end_s': end,
            'playback_speed': speed, 'source_type': 'accepted native RGB recordings',
            'media': json.loads(subprocess.check_output([
                'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                'stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size',
                '-of', 'json', str(path)], text=True))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('collection', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    folder = args.collection
    output = args.output or folder/'preview'
    output.mkdir(parents=True, exist_ok=False)
    summary = json.loads((folder/'collection_summary.json').read_text())
    version = summary['config'].rsplit('_', 1)[-1]
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
    sheet = Image.new('RGB', (960, 280*len(summary['accepted'])), 'white')
    draw = ImageDraw.Draw(sheet)
    reports = {}
    for index, item in enumerate(summary['accepted']):
        native = folder/'candidates'/f"seed_{item['seed']:04d}"
        info = json.loads((native/'scene_info.json').read_text())
        times = {row['state']: row['time'] for row in info['fsm_transitions']}
        prefix = f"seed_{item['seed']:04d}_{item['scene_profile']}"
        label = f"W1 {version} | {item['scene_profile']} | junction grasp | 4x playback"
        reports[prefix+'_complete_4x.mp4'] = make_movie(native, output/(prefix+'_complete_4x.mp4'), label, 4)
        reports[prefix+'_tool_1x.mp4'] = make_movie(native, output/(prefix+'_tool_1x.mp4'),
            f"W1 {version} | {item['scene_profile']} | tool grasp - stir - return | 1x",
            1, times['SPATULA_APPROACH'], times['FINAL_PARK'])
        if info.get('stir_recovery'):
            reports[prefix+'_recovery_1x.mp4'] = make_movie(native, output/(prefix+'_recovery_1x.mp4'),
                f"W1 {version} | high start - missed probe - expert correction - stir | 1x",
                1, times['STIR_RECOVERY_SETUP'], times['STIR_WITHDRAW'])
        hdf = folder/f'w1_finals_real/w1_g2/data/episode_{index:07d}.hdf5'
        with h5py.File(hdf, 'r') as data:
            phases = data['additional_info/fsm_state'].asstr()[:]
            for col, phase in enumerate(('PAIR_1_GRASP', 'STIR_PUSH', 'SPATULA_RETURN_RELEASE')):
                indices = np.flatnonzero(phases == phase)
                if not len(indices):
                    raise ValueError('Missing phase: '+phase)
                k = int(indices[len(indices)//2])
                frame = decode_image_bit(data['vision/cam_head/colors'][k])
                sheet.paste(Image.fromarray(frame).resize((320, 240)), (col*320, index*280))
                draw.text((col*320+4, index*280+242), item['scene_profile'], font=font, fill='black')
                draw.text((col*320+4, index*280+260), phase, font=font, fill='black')
            initial = decode_image_bit(data['vision/cam_head/colors'][0])
            Image.fromarray(initial).save(output/(prefix+'_initial.png'))
        print('Rendered '+prefix, flush=True)
    sheet.save(output/'storyboard.jpg', quality=93)
    (output/'video_validation.json').write_text(json.dumps(reports, indent=2)+'\n')


if __name__ == '__main__':
    main()
