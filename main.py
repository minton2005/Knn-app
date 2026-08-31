import os
import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# --- 1. โหลดข้อมูลและเตรียม Data Preprocessing ---
FILE_PATH = "dataset.csv"

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(
        f"หาไฟล์ {FILE_PATH} ไม่พบ! กรุณาตรวจสอบว่าวางไฟล์ไว้ในโฟลเดอร์เดียวกันหรือยัง"
    )

df = pd.read_csv(FILE_PATH)

# เลือก 5 Features หลักที่เป็นตัวเลขสำหรับการทำนาย
FEATURE_COLS = ["Age", "Height", "Weight", "FCVC", "NCP"]
TARGET_COL = "NObeyesdad"  # คอลัมน์ผลลัพธ์ทำนายระดับความอ้วน

# จัดการ missing values (ถ้ามี)
df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# Normalization ข้อมูลเพื่อให้คำนวณระยะทาง KNN ได้แม่นยำ
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# แบ่งข้อมูลทำ Train/Test เพื่อวัดประสิทธิภาพโมเดล
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# --- 2. สร้างหน้าต่างหลัก Tkinter GUI ---
root = tk.Tk()
root.title("KNN Obesity Level Prediction App")
root.geometry("1100x700")
root.configure(bg="#f4f6f9")

# Style สำหรับ UI
style = ttk.Style()
style.theme_use("clam")
style.configure("TLabel", font=("Helvetica", 10), background="#f4f6f9")
style.configure("TButton", font=("Helvetica", 10, "bold"))

# Header
header_frame = tk.Frame(root, bg="#2c3e50", pady=10)
header_frame.pack(fill="x")
header_label = tk.Label(
    header_frame,
    text="โปรแกรมจำแนกระดับภาวะน้ำหนักด้วย k-Nearest Neighbors (k-NN)",
    font=("Helvetica", 16, "bold"),
    fg="white",
    bg="#2c3e50",
)
header_label.pack()

# Main Container
main_frame = tk.Frame(root, bg="#f4f6f9", padx=15, pady=15)
main_frame.pack(fill="both", expand=True)

# ----------------- โซนฝั่งซ้าย: Input Form & Settings -----------------
left_frame = tk.LabelFrame(
    main_frame,
    text=" Input & Parameters ",
    font=("Helvetica", 11, "bold"),
    bg="#ffffff",
    padx=15,
    pady=15,
)
left_frame.pack(side="left", fill="y", padx=(0, 10))

# รายการกรอกข้อมูล Inputs
inputs = {}
field_labels = {
    "Age": "อายุ (Age - ปี):",
    "Height": "ส่วนสูง (Height - เมตร เช่น 1.70):",
    "Weight": "น้ำหนัก (Weight - กก.):",
    "FCVC": "ความถี่ทานผัก (FCVC 1-3):",
    "NCP": "มื้อหลักต่อวัน (NCP 1-4):",
}

for col, label_text in field_labels.items():
    lbl = tk.Label(left_frame, text=label_text, bg="#ffffff", anchor="w")
    lbl.pack(fill="x", pady=(5, 0))
    ent = ttk.Entry(left_frame, font=("Helvetica", 10))
    ent.pack(fill="x", pady=(0, 5))
    inputs[col] = ent

# ตัวเลือกค่า k (k-NN Parameter)
k_label = tk.Label(
    left_frame,
    text="เลือกจำนวนเพื่อนบ้าน (k-Neighbors):",
    bg="#ffffff",
    anchor="w",
)
k_label.pack(fill="x", pady=(10, 0))
k_combo = ttk.Combobox(
    left_frame, values=["1", "3", "5", "7", "9"], state="readonly"
)
k_combo.set("3")  # ค่าเริ่มต้น k=3
k_combo.pack(fill="x", pady=(0, 15))


# ฟังก์ชัน Data Validation และ การทำนาย (Predict)
def predict_obesity():
    # 1. Validation เช็คค่าว่าง และประเภทข้อมูล
    input_values = []
    val_dict = {}

    for col in FEATURE_COLS:
        val_str = inputs[col].get().strip()
        if not val_str:
            messagebox.showwarning(
                "ข้อมูลไม่ครบถ้วน", f"กรุณากรอกข้อมูลในช่อง '{field_labels[col]}'"
            )
            return
        try:
            val = float(val_str)
            if val <= 0:
                messagebox.showerror(
                    "ข้อมูลผิดพลาด",
                    f"ค่าของ '{field_labels[col]}' ต้องมากกว่า 0",
                )
                return
            val_dict[col] = val
            input_values.append(val)
        except ValueError:
            messagebox.showerror(
                "ข้อมูลผิดพลาด",
                f"กรุณากรอกตัวเลขที่ถูกต้องในช่อง '{field_labels[col]}'",
            )
            return

    # 2. Validation เช็คขอบเขตความถูกต้องของข้อมูล (Logical Bounds)
    if val_dict["Height"] > 3.0:
        messagebox.showwarning(
            "ข้อมูลไม่สมเหตุสมผล",
            "กรุณากรอกส่วนสูงในหน่วย 'เมตร' เช่น 1.65 หรือ 1.70 (ไม่ใช่เซนติเมตร)",
        )
        return

    if not (1 <= val_dict["FCVC"] <= 3):
        messagebox.showwarning(
            "ข้อมูลไม่ถูกต้อง",
            "ค่าความถี่ทานผัก (FCVC) ต้องอยู่ระหว่าง 1 ถึง 3 เท่านั้น",
        )
        return

    if not (1 <= val_dict["NCP"] <= 4):
        messagebox.showwarning(
            "ข้อมูลไม่ถูกต้อง",
            "จำนวนมื้อหลักต่อวัน (NCP) ต้องอยู่ระหว่าง 1 ถึง 4 เท่านั้น",
        )
        return

    # 3. ทำนายผลด้วย KNN
    try:
        k_val = int(k_combo.get())
        knn = KNeighborsClassifier(n_neighbors=k_val)
        knn.fit(X_train, y_train)

        # คำนวณ Accuracy ล่าสุด
        acc = accuracy_score(y_test, knn.predict(X_test)) * 100
        acc_label.config(text=f"Model Accuracy (k={k_val}): {acc:.2f}%")

        # สเกลข้อมูล Input ใหม่
        input_scaled = scaler.transform([input_values])
        prediction = knn.predict(input_scaled)[0]

        # แสดงผลลัพธ์
        result_label.config(text=f"ผลลัพธ์การทำนาย:\n{prediction}")

    except Exception as e:
        messagebox.showerror("Error", f"เกิดข้อผิดพลาดในการคำนวณ: {str(e)}")


# ปุ่ม Predict
btn_predict = tk.Button(
    left_frame,
    text="ทำนายผล (Predict)",
    command=predict_obesity,
    bg="#27ae60",
    fg="white",
    font=("Helvetica", 11, "bold"),
    pady=8,
    cursor="hand2",
)
btn_predict.pack(fill="x", pady=10)

# แสดงผลลัพธ์การทำนาย
result_frame = tk.Frame(left_frame, bg="#e8f8f5", relief="solid", bd=1, pady=10)
result_frame.pack(fill="x", pady=10)

result_label = tk.Label(
    result_frame,
    text="ผลลัพธ์การทำนาย:\n-",
    font=("Helvetica", 12, "bold"),
    fg="#16a085",
    bg="#e8f8f5",
)
result_label.pack()

acc_label = tk.Label(
    left_frame, text="Model Accuracy: -", font=("Helvetica", 9), bg="#ffffff"
)
acc_label.pack(pady=5)


# ----------------- โซนฝั่งขวา: Data Training Display Table -----------------
right_frame = tk.LabelFrame(
    main_frame,
    text=f" ข้อมูลชุดฝึกฝน (Training Dataset: {len(df)} รายการ) ",
    font=("Helvetica", 11, "bold"),
    bg="#ffffff",
    padx=10,
    pady=10,
)
right_frame.pack(side="right", fill="both", expand=True)

# ช่อง Search สำหรับค้นหาข้อมูลในตาราง
search_frame = tk.Frame(right_frame, bg="#ffffff")
search_frame.pack(fill="x", pady=(0, 10))

tk.Label(search_frame, text="ค้นหาข้อมูล:", bg="#ffffff").pack(
    side="left", padx=(0, 5)
)
search_entry = ttk.Entry(search_frame)
search_entry.pack(side="left", fill="x", expand=True, padx=(0, 5))


def search_data():
    query = search_entry.get().strip().lower()
    for row in tree.get_children():
        tree.delete(row)

    if query:
        # ค้นหาทั้งจาก Target และค่าตัวเลขในคอลัมน์ต่างๆ
        mask = df[TARGET_COL].astype(str).str.lower().str.contains(query)
        for col in FEATURE_COLS:
            mask |= df[col].astype(str).str.lower().str.contains(query)
        filtered_df = df[mask]
    else:
        filtered_df = df

    for idx, row in filtered_df.head(500).iterrows():
        tree.insert(
            "",
            "end",
            values=(
                row["Age"],
                row["Height"],
                row["Weight"],
                row["FCVC"],
                row["NCP"],
                row[TARGET_COL],
            ),
        )


btn_search = ttk.Button(search_frame, text="ค้นหา", command=search_data)
btn_search.pack(side="right")

# ตารางแสดงข้อมูล Treeview
columns = ("Age", "Height", "Weight", "FCVC", "NCP", "Target")
tree = ttk.Treeview(right_frame, columns=columns, show="headings", height=18)

tree.heading("Age", text="Age")
tree.heading("Height", text="Height")
tree.heading("Weight", text="Weight")
tree.heading("FCVC", text="FCVC")
tree.heading("NCP", text="NCP")
tree.heading("Target", text="Obesity Level")

tree.column("Age", width=60, anchor="center")
tree.column("Height", width=70, anchor="center")
tree.column("Weight", width=70, anchor="center")
tree.column("FCVC", width=60, anchor="center")
tree.column("NCP", width=60, anchor="center")
tree.column("Target", width=180, anchor="w")

# Add Scrollbar
scrollbar = ttk.Scrollbar(right_frame, orient="vertical", command=tree.yview)
tree.configure(yscroll=scrollbar.set)
scrollbar.pack(side="right", fill="y")
tree.pack(fill="both", expand=True)

# โหลดข้อมูลเข้าตาราง (แสดงผล 500 รายการแรกเพื่อความรวดเร็วในการโหลด)
for idx, row in df.head(500).iterrows():
    tree.insert(
        "",
        "end",
        values=(
            row["Age"],
            row["Height"],
            row["Weight"],
            row["FCVC"],
            row["NCP"],
            row[TARGET_COL],
        ),
    )

root.mainloop()