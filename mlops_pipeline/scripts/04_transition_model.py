from sklearn.datasets import load_wine
import mlflow
import mlflow.pyfunc  # เพิ่มบรรทัดนี้

def load_and_predict():
    MODEL_NAME = "wine-classifier-prod"
    MODEL_STAGE = "Staging"  # เปลี่ยนเป็น "Production" ถ้า promote แล้ว

    print(f"Loading model '{MODEL_NAME}' from stage '{MODEL_STAGE}'...")
    try:
        model = mlflow.pyfunc.load_model(model_uri=f"models:/{MODEL_NAME}/{MODEL_STAGE}")
    except Exception as e:
        print("\n❌ Load model failed.")
        print("สาเหตุที่พบบ่อย: ยังไม่ได้ตั้ง Stage หรือ Tracking URI ไม่ถูกต้อง")
        print("ตรวจใน UI: Models → เลือกเวอร์ชัน → ตั้ง Stage เป็น Staging/Production")
        print(f"รายละเอียด: {e}")
        return

    X, y = load_wine(return_X_y=True, as_frame=False)
    sample = X[0:1]
    pred = model.predict(sample)

    print("-"*30)
    print("Sample features:", sample[0])
    print("Predicted Label:", pred[0])
    print("Actual Label   :", y[0])
    print("-"*30)

if __name__ == "__main__":
    load_and_predict()
