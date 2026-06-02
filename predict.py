import joblib

model = joblib.load("student_model.pkl")

hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance (%): "))

prediction = model.predict([[hours, attendance]])

print("Predicted Marks:", round(prediction[0],2))