import os

def rename_files():
    # Get all files in the current directory
    files = [f for f in os.listdir('.') if os.path.isfile(f)]
    
    for filename in files:
        # Skip the script itself and hidden files
        if filename == os.path.basename(__file__) or filename.startswith('.'):
            continue
            
        # If the filename contains spaces, replace them with underscores
        if ' ' in filename:
            new_filename = filename.replace(' ', '_')
            try:
                os.rename(filename, new_filename)
                print(f'Renamed: "{filename}" -> "{new_filename}"')
            except OSError as e:
                print(f'Error renaming "{filename}": {e}')

if __name__ == "__main__":
    rename_files()

