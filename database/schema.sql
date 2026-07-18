-- GenAI BI Assistant — sample schema
CREATE DATABASE IF NOT EXISTS genai_bi;
USE genai_bi;

CREATE TABLE IF NOT EXISTS regions (
    region_id   INT AUTO_INCREMENT PRIMARY KEY,
    region_name VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS products (
    product_id   INT AUTO_INCREMENT PRIMARY KEY,
    product_name VARCHAR(150) NOT NULL,
    category     VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS sales (
    sale_id      INT AUTO_INCREMENT PRIMARY KEY,
    sale_date    DATE NOT NULL,
    product_id   INT NOT NULL,
    region_id    INT NOT NULL,
    units_sold   INT NOT NULL,
    unit_price   DECIMAL(10, 2) NOT NULL,
    revenue      DECIMAL(12, 2) NOT NULL,
    marketing_spend DECIMAL(10, 2) DEFAULT 0,
    FOREIGN KEY (product_id) REFERENCES products(product_id),
    FOREIGN KEY (region_id) REFERENCES regions(region_id)
);

CREATE INDEX idx_sales_date ON sales(sale_date);

-- Seed a few reference rows (bulk sales data is loaded via data/sample_sales_data.csv
-- through the app's CSV import fallback, or your own ETL into this table).
INSERT IGNORE INTO regions (region_name) VALUES
    ('North'), ('South'), ('East'), ('West');

INSERT IGNORE INTO products (product_name, category) VALUES
    ('Wireless Headphones', 'Electronics'),
    ('Smart Watch', 'Electronics'),
    ('Garden Hose', 'Home & Garden'),
    ('Patio Set', 'Home & Garden'),
    ('Running Shoes', 'Apparel'),
    ('Winter Jacket', 'Apparel');
