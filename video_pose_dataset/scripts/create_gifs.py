import os

import imageio


def create_gifs_from_images(folder_path):
    # Get list of all image files in the folder and sort them
    image_files = sorted(
        [f for f in os.listdir(folder_path) if f.endswith(".jpg")]
    )

    # Number of images for each GIF
    num_images_per_gif = 60

    # Frame rate
    fps = 10

    # Create GIFs
    for i in range(0, len(image_files), num_images_per_gif):
        gif_images = []
        for j in range(num_images_per_gif):
            image_index = i + j
            if image_index < len(image_files):
                image_path = os.path.join(
                    folder_path, image_files[image_index]
                )
                gif_images.append(imageio.imread(image_path))
            else:
                break  # If there are fewer images break

        if gif_images:
            output_path = os.path.join(
                "outputs", "gifs", f"output_{i // num_images_per_gif:03d}.gif"
            )
            imageio.mimsave(output_path, gif_images, fps=fps)
            print(f"GIF saved: {output_path}")


create_gifs_from_images("OpenDV-YouTube/full_visual/J_Utah/--I-TdCe2_g/")
