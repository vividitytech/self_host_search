"""Create sample SQLite database with realistic data for testing."""
import sqlite3
from pathlib import Path

DB = Path(__file__).parent / "sample_db" / "main.db"
DB.parent.mkdir(parents=True, exist_ok=True)

conn = sqlite3.connect(str(DB))
conn.executescript("""
CREATE TABLE IF NOT EXISTS products (
    id INTEGER PRIMARY KEY, name TEXT, category TEXT,
    price REAL, rating REAL, stock INTEGER, description TEXT
);
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY, name TEXT, email TEXT, country TEXT, tier TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER,
    quantity INTEGER, total REAL, status TEXT, order_date TEXT
);

INSERT OR IGNORE INTO products VALUES
  (1,'Wireless Headphones','Audio',89.99,4.7,142,'40hr battery, ANC, Bluetooth 5.2'),
  (2,'Mechanical Keyboard','Input',129.99,4.5,88,'Cherry MX Blue, RGB, aluminium'),
  (3,'USB-C Hub 7-in-1','Accessory',39.99,4.4,310,'3xUSB-A, HDMI 4K, SD, 100W PD'),
  (4,'Portable SSD 1TB','Storage',74.99,4.8,55,'1050MB/s, USB 3.2 Gen 2'),
  (5,'Smart Desk Lamp','Accessory',44.99,4.3,200,'15W Qi charging, 5 brightness levels'),
  (6,'Webcam 4K','Video',79.99,4.6,73,'4K@30fps, auto-focus, dual mic'),
  (7,'Laptop Stand','Accessory',29.99,4.2,450,'Adjustable aluminium, 11-17 inch'),
  (8,'Wireless Mouse','Input',34.99,4.5,260,'2.4GHz + Bluetooth, silent clicks'),
  (9,'Monitor Light Bar','Accessory',24.99,4.1,180,'USB-C powered, no screen glare'),
  (10,'NVMe SSD 2TB','Storage',119.99,4.9,30,'7000MB/s read, PCIe 4.0 M.2');

INSERT OR IGNORE INTO customers VALUES
  (1,'Alice Johnson','alice@example.com','US','vip'),
  (2,'Bob Smith','bob@example.com','UK','premium'),
  (3,'Carla Diaz','carla@example.com','ES','standard');

INSERT OR IGNORE INTO orders VALUES
  (1,1,1,1,89.99,'delivered','2025-11-01'),
  (2,1,4,2,149.98,'delivered','2025-11-15'),
  (3,2,2,1,129.99,'shipped','2026-01-10'),
  (4,3,3,1,39.99,'pending','2026-02-20');
""")
conn.commit()
conn.close()
print(f"✓ Sample DB created: {DB}")
