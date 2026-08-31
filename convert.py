import pandas as pd

# โหลดไฟล์ Excel (เปลี่ยนชื่อไฟล์ให้ตรงกับของคุณ)
input_file = "data.xlsx"
output_file = "dataset.csv"

# อ่านและแปลงเป็น CSV
df = pd.read_excel(input_file)
df.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"แปลงไฟล์สำเร็จแล้ว! ได้ไฟล์ {output_file}")
print("--- ข้อมูลเบื้องต้น ---")
print(f"จำนวนแถว (Rows): {df.shape[0]}")
print(f"จำนวนคอลัมน์ (Columns): {df.shape[1]}")
print("รายชื่อคอลัมน์:", list(df.columns))