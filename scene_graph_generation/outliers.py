import os
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script to identify outliers in scene graph generation.")
    parser.add_argument('--video_id', type=str, required=True, help='ID of the video to process')
    args = parser.parse_args()
    data_path = os.path.join('/beegfs-scratch/speirone/predictions/resized/', args.video_id, 'data', 'graphs_clip')
    graphs = sorted(os.listdir(data_path))

    outliers = []
    for i in range(len(graphs) - 1):
        first_frame = int(graphs[i].split('_')[-1].split('.')[0])
        second_frame = int(graphs[i + 1].split('_')[-1].split('.')[0])
        if first_frame != second_frame - 1:
            outliers.append(graphs[i])

    print(outliers)
    # 62849d05-9673-4f68-a84e-c2a4293c8af7
    # ['graph_frame_000037.json', 'graph_frame_000121.json']
    # /beegfs-scratch/speirone/predictions/resized/62849d05-9673-4f68-a84e-c2a4293c8af7/data/crop/frame_000038_stove_.png
    # scp speirone@hpc-legionlogin.polito.it:/beegfs-scratch/speirone/predictions/resized/62849d05-9673-4f68-a84e-c2a4293c8af7/data/crop/frame_000038_stove_.png

    # c79e05d5-eaf6-4323-a707-744020743037
    # frame 4015