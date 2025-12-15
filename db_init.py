# db_init.py
import mysql.connector
from mysql.connector import errorcode

DB_ADMIN_HOST = "localhost"
DB_ADMIN_USER = "root"
DB_ADMIN_PASS = "Aaron@575"   # <- edit this
DB_NAME = "anpr_db"

TABLE_DDL = (
    "CREATE TABLE IF NOT EXISTS `scans` ("
    "  `id` int NOT NULL AUTO_INCREMENT,"
    "  `plate` varchar(64) DEFAULT NULL,"
    "  `image_path` varchar(255) DEFAULT NULL,"
    "  `scanned_at` DATETIME,"
    "  PRIMARY KEY (`id`),"
    "  KEY `plate_idx` (`plate`)"
    ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;"
)

def main():
    print("Connecting to MySQL...")
    try:
        conn = mysql.connector.connect(
            host=DB_ADMIN_HOST,
            user=DB_ADMIN_USER,
            password=DB_ADMIN_PASS
        )
        print("Connected:", conn.get_server_info())
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}` DEFAULT CHARACTER SET utf8mb4")
        print(f"Database ensured: {DB_NAME}")
        conn.database = DB_NAME

        # If scans table exists and has raw_text column, drop that column
        cursor.execute("SHOW TABLES LIKE 'scans'")
        exists = cursor.fetchone()
        if exists:
            # check for column
            cursor.execute("""
                SELECT COLUMN_NAME FROM information_schema.COLUMNS
                WHERE TABLE_SCHEMA=%s AND TABLE_NAME='scans' AND COLUMN_NAME='raw_text'
            """, (DB_NAME,))
            col = cursor.fetchone()
            if col:
                print("Found old column raw_text — dropping it.")
                try:
                    cursor.execute("ALTER TABLE scans DROP COLUMN raw_text")
                    print("Dropped raw_text column.")
                except Exception as e:
                    print("Could not drop raw_text column:", e)

        # create table if not exists (this DDL does not include raw_text)
        print("Ensuring scans table schema (without raw_text)...")
        cursor.execute(TABLE_DDL)
        print("Table ensured.")
        conn.close()
        print("DONE — Database and table ready!")
    except Exception as e:
        print("ERROR:", e)

if __name__ == "__main__":
    main()
