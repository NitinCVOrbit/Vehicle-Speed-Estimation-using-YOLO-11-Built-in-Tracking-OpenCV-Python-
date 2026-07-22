# 🚗 Vehicle Speed Estimation using YOLO 11 + Built-in Tracker

This project implements a **Vehicle Speed Estimation System** using **YOLO 11 (Ultralytics)** with its built-in tracking feature and OpenCV.

The system detects vehicles, assigns unique tracking IDs, detects line-crossing events, and calculates real-world speed using distance and time between two reference lines.

---

## 📌 Features

- ✅ Vehicle Detection (Car, Motorcycle, Bus, Truck)
- ✅ Built-in YOLO Tracking (`persist=True`)
- ✅ Line Crossing Detection
- ✅ Real-world Speed Calculation (km/h)
- ✅ Bounding Boxes + Speed Labels
- ✅ Output Video Saving
- ✅ Clean and Simple Implementation

---

## 🧠 How It Works

1. Two horizontal reference lines (Line A & Line B) are placed on the road.
2. When a vehicle crosses Line A → frame number is stored.
3. When it crosses Line B → second frame number is stored.
4. Time is calculated using FPS.
5. Speed is computed using:
   
---

## 🚀 Applications

- Traffic Monitoring Systems
- Smart City Projects
- Surveillance Systems
- Road Safety Analysis
- AI-based Speed Detection

---

## 🎥 Tutorial

Watch the complete tutorial on the CV Orbit YouTube channel.
[https://youtu.be/GmqPDXdOMS4](https://youtu.be/EI2DxgwnG4s)

⭐ If you find this project useful, don't forget to star the repository!
