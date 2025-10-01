import pickle

# Assume 'my_data.pkl' exists and contains a pickled dictionary
try:
    with open('face_db.pkl', 'rb') as f:
        loaded_dict = pickle.load(f)
    print("Successfully loaded data from my_data.pkl:")
    print(loaded_dict)
except FileNotFoundError:
    print("Error: my_data.pkl not found. Please ensure the file exists.")
except Exception as e:
    print(f"An error occurred while loading the pickle file: {e}")