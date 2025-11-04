import sqlite3

conn = sqlite3.connect('instance/predictions')
cursor = conn.cursor()

cursor.execute("SELECT * FROM prediction_record")
rows = cursor.fetchall()

for row in rows:
    print(row)

conn.close()
