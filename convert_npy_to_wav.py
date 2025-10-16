import numpy as np
import soundfile as sf
import os

# Path to your features folder
features_folder = "features"

# Choose a file from the list
file_name = "aut_Recording_10dheeraj.m4a.npy"  # replace with any file from your list
file_path = os.path.join(features_folder, file_name)

# Load the NumPy array
data = np.load(file_path)

# Save as a playable .wav
output_file = "output.wav"
sf.write(output_file, data, 44100)  # 44100 is a standard sample rate

print(f"Saved {output_file}. You can now play it!")
