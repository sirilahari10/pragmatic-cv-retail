# 👁️ Pragmatic CV: Retail Shelf Anomaly Detection

**The Problem:**
Customers in the retail and consumer packaged goods (CPG) space don't just want bounding boxes; they want to know the financial impact of out-of-stock items. Computer vision models often fail in production because they lack this business logic layer.

**The Solution:**
This repository demonstrates a pragmatic Applied AI pipeline using PyTorch. 
1. **Computer Vision Layer:** Uses a pre-trained deep learning model (ResNet) to extract visual features from retail shelf images.
2. **Anomaly Detection:** Flags structural anomalies (empty shelf space or misplaced items) using statistical baseline variance.
3. **Business Logic Layer:** Translates the visual anomaly into actionable business insights (e.g., automated restock alerts and estimated lost revenue).

**Why this matters:**
Taking AI from "idea to impact" means building models that directly interface with downstream business decisions.

**Tech Stack:** Python, PyTorch, Torchvision, OpenCV, Pandas, NumPy.
