# app/settings.py
import os

database_name = os.getenv("MONGO_DB_NAME", "mydb")
mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
print(database_name, mongo_uri)