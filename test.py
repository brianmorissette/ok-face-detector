import face_recognition
import cv2
import os

# Configuration
KNOWN_FACES_DIR = "known_faces"
UNKNOWN_FACES_DIR = "unknown_faces"
TOLERANCE = 0.6  # Lower = stricter matching (0.6 is standard)
MODEL = "hog"  # Use "cnn" for more accuracy if you have a GPU (slower on CPU)

def load_known_faces():
    """
    Loads images from the KNOWN_FACES_DIR and creates embeddings.
    """
    known_encodings = []
    known_names = []

    print("Loading known faces...")

    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.startswith("."): continue # Skip hidden files

        # Load image
        filepath = os.path.join(KNOWN_FACES_DIR, filename)
        image = face_recognition.load_image_file(filepath)

        # Get encoding (assuming 1 face per training image)
        try:
            encoding = face_recognition.face_encodings(image)[0]
            known_encodings.append(encoding)
            
            # Use filename (without extension) as the person's name
            name = os.path.splitext(filename)[0]
            known_names.append(name)
            print(f"Loaded: {name}")
        except IndexError:
            print(f"Warning: No face found in {filename}. Skipping.")

    return known_encodings, known_names

def recognize_faces(image_path, known_encodings, known_names):
    """
    Identifies faces in a target image.
    """
    print(f"\nProcessing {image_path}...")
    image = face_recognition.load_image_file(image_path)
    
    # Find all faces and encodings in the unknown image
    locations = face_recognition.face_locations(image, model=MODEL)
    
    # If no faces found, try rotating the image
    if not locations:
        # Try rotating 90 degrees clockwise
        image_90 = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        locations_90 = face_recognition.face_locations(image_90, model=MODEL)
        if locations_90:
            image = image_90
            locations = locations_90
        else:
            # Try rotating 180 degrees
            image_180 = cv2.rotate(image, cv2.ROTATE_180)
            locations_180 = face_recognition.face_locations(image_180, model=MODEL)
            if locations_180:
                image = image_180
                locations = locations_180
            else:
                # Try rotating 270 degrees (90 counter-clockwise)
                image_270 = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                locations_270 = face_recognition.face_locations(image_270, model=MODEL)
                if locations_270:
                    image = image_270
                    locations = locations_270

    encodings = face_recognition.face_encodings(image, locations)

    if not encodings:
        print(f"  - No faces found in {image_path}")
        return

    for face_encoding in encodings:
        # Compare unknown face to known faces
        results = face_recognition.compare_faces(known_encodings, face_encoding, TOLERANCE)
        match = None

        if True in results:
            # If there's a match, find the index of the first match
            match_index = results.index(True)
            match = known_names[match_index]
            print(f"  - Found: {match}")
        else:
            match = "Unknown"
            print(f"  - Found: {match}")

# --- Main Execution ---
if __name__ == "__main__":
    # 1. Train the model (load known faces)
    known_encodings, known_names = load_known_faces()

    # 2. Test on images in the unknown folder
    for filename in os.listdir(UNKNOWN_FACES_DIR):
        if filename.startswith("."): continue
        filepath = os.path.join(UNKNOWN_FACES_DIR, filename)
        recognize_faces(filepath, known_encodings, known_names)
