import firebase_admin
from firebase_admin import credentials, db

cred = credentials.Certificate("serviceAccountKey.json")

firebase_admin.initialize_app(cred, {
    "databaseURL": "https://smart-surveillance-demo2-default-rtdb.asia-southeast1.firebasedatabase.app/"  # Replace with your actual Firebase database URL
})

ref = db.reference("test")

ref.push({
    "message": "Firebase is working!",
    "status": "success"
})

print("Data pushed successfully.")
