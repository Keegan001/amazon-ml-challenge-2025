import os
count = 0
for root, _, files in os.walk(os.path.join('train')):
    for file_name in files:
        # Check for common image file extensions
        if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
           count += 1
           print(f"{count}. {file_name}")
        