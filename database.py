import sqlite3

def init_db():
    conn = sqlite3.connect("predictions.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            source TEXT,
            label TEXT,
            confidence REAL
        )
    ''')
    c.execute('''
        CREATE TABLE IF NOT EXISTS people (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            role TEXT,
            threshold REAL,
            notes TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_prediction(timestamp, source, label, confidence):
    conn = sqlite3.connect("predictions.db")
    c = conn.cursor()
    c.execute("INSERT INTO predictions (timestamp, source, label, confidence) VALUES (?, ?, ?, ?)",
              (timestamp, source, label, confidence))
    conn.commit()
    conn.close()
