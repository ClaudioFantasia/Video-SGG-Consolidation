
'''
Module to trim a video into segments and optionally extract frames from the trimmed segments.
'''
import os
import cv2 as cv

from argparse import ArgumentParser


def extract_frames(data_path : str=None,
                   fps_out : int=5,
                   save_path : str='/data/datasets/Ego4d/frames/video_id'):
    
    vidcap = cv.VideoCapture(data_path)
    assert vidcap.isOpened(), "Error opening video file"

    fps_in = vidcap.get(cv.CAP_PROP_FPS)

    index_in = -1
    index_out = -1

    while True:
        success = vidcap.grab()
        if not success: break
        index_in += 1

        out_due = int(index_in / fps_in * fps_out)
        if out_due > index_out:
            success, frame = vidcap.retrieve()
            frame = cv.resize(frame, (320, 240))
            if not success: break
            index_out += 1

            cv.imwrite(f"{save_path}/{index_out:06d}.png", frame)

    vidcap.release()

if __name__ == "__main__":
    args = ArgumentParser(description="Extract frames from a video at a specified FPS.")
    args.add_argument("--data_path", type=str, default="/data/datasets/Ego4d/resized_videos")
    args.add_argument("--id_list", type=str, default="/home/msabato/SGG-Consolidation/video_ids/video_ids_part_7.txt")
    args.add_argument("--fps_out", type=int, default=5)
    args.add_argument("--save_path", type=str, default="/data/datasets/Ego4d_Kitchens/frames_5fps")
    args = args.parse_args()

    with open(args.id_list, 'r') as f:
        video_list = f.read().splitlines()
    for video_id in video_list:
        print(f'Processing video: {video_id}')
        os.makedirs(os.path.join(args.save_path, video_id), exist_ok=True)
        extract_frames(data_path=os.path.join(args.data_path, video_id + ".mp4"),
                    fps_out=args.fps_out,
                    save_path=os.path.join(args.save_path, video_id))