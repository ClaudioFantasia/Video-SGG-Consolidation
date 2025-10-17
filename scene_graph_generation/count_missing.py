import pandas as pd

if __name__ == "__main__":
    import os
    data = pd.DataFrame(columns=['video_id', 'num_captions', 'num_frames'])

    data_path = '/data/datasets/Ego4d_Kitchens'

    for video_id in os.listdir(os.path.join(data_path, 'predictions/resized')):
        captions_path = os.path.join(data_path, 'predictions/resized', video_id, 'data/captions')
        tot_captions = len(os.listdir(captions_path))
        frames_path = os.path.join(data_path, 'frames_5fps', video_id)
        tot_frames = len(os.listdir(frames_path))

        print(f'Video {video_id} has {tot_captions} captions and {tot_frames} frames')

        data = pd.concat([data, pd.DataFrame([[video_id, tot_captions, tot_frames]], columns=['video_id', 'num_captions', 'num_frames'])], ignore_index=True)

    data.to_csv('num_captions_frames.csv', index=False)