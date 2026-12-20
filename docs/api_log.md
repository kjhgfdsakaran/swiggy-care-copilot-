# API Request Log

Captured request-response payloads from the FastAPI app (`src/api.py`). All timings are in milliseconds.

## Server Startup Command

```powershell
python app.py
```

## Request-Response Pairs

### Request 1: /predict-risk (Valid)

- **Endpoint**: /predict-risk
- **Status**: 200
- **Response Time**: 145.47 ms

**Request JSON**:
```json
{
  "order_id": "ORD000266"
}
```

**Response JSON**:
```json
{
  "order_id": "ORD000266",
  "refund_probability": 0.6646566987037659,
  "threshold": 0.2,
  "is_risky": true,
  "flag": true
}
```

### Request 2: /predict-risk (Unknown)

- **Endpoint**: /predict-risk
- **Status**: 404
- **Response Time**: 5.72 ms

**Request JSON**:
```json
{
  "order_id": "ORD999999"
}
```

**Response JSON**:
```json
{
  "detail": "Order not found"
}
```

### Request 3: /predict-risk (Invalid)

- **Endpoint**: /predict-risk
- **Status**: 400
- **Response Time**: 3.8 ms

**Request JSON**:
```json
{
  "order_id": ""
}
```

**Response JSON**:
```json
{
  "detail": "Invalid order ID"
}
```

### Request 4: /triage (Valid)

- **Endpoint**: /triage
- **Status**: 200
- **Response Time**: 15.3 ms

**Request JSON**:
```json
{
  "message": "My order is very late."
}
```

**Response JSON**:
```json
{
  "message": "My order is very late.",
  "category": "Late Delivery",
  "confidence": 0.4412614407502195
}
```

### Request 5: /triage (Valid)

- **Endpoint**: /triage
- **Status**: 200
- **Response Time**: 5.17 ms

**Request JSON**:
```json
{
  "message": "How do I get a refund?"
}
```

**Response JSON**:
```json
{
  "message": "How do I get a refund?",
  "category": "Refund Status",
  "confidence": 0.950361676605144
}
```

### Request 6: /triage (Invalid)

- **Endpoint**: /triage
- **Status**: 400
- **Response Time**: 4.63 ms

**Request JSON**:
```json
{
  "message": " "
}
```

**Response JSON**:
```json
{
  "detail": "Message cannot be empty"
}
```

### Request 7: /ask (Valid)

- **Endpoint**: /ask
- **Status**: 200
- **Response Time**: 2743.73 ms

**Request JSON**:
```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "session_123"
}
```

**Response JSON**:
```json
{
  "session_id": "session_123",
  "response": {
    "answer": "P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]",
    "trace": [
      {
        "thought": "Searching policy",
        "action": "search_policy",
        "action_input": "Hi, I am Aarav from Pune.",
        "observation": [
          {
            "policy_id": "P09",
            "text": "P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.",
            "score": 0.10257178652708517
          },
          {
            "policy_id": "P06",
            "text": "P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.",
            "score": 0.10178260225708055
          },
          {
            "policy_id": "P01",
            "text": "P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.08461749157418937
          }
        ]
      }
    ]
  },
  "answer": "P09 - Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]",
  "trace": [
    {
      "thought": "Searching policy",
      "action": "search_policy",
      "action_input": "Hi, I am Aarav from Pune.",
      "observation": [
        {
          "policy_id": "P09",
          "text": "P09 - Account and Mobile Number Changes\nThe registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification.",
          "score": 0.10257178652708517
        },
        {
          "policy_id": "P06",
          "text": "P06 - Cash on Delivery Rules\nCash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.",
          "score": 0.10178260225708055
        },
        {
          "policy_id": "P01",
          "text": "P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
          "score": 0.08461749157418937
        }
      ]
    }
  ]
}
```

### Request 8: /ask (Valid)

- **Endpoint**: /ask
- **Status**: 200
- **Response Time**: 24.91 ms

**Request JSON**:
```json
{
  "message": "Will I get compensation for ORD000266?",
  "session_id": "session_123"
}
```

**Response JSON**:
```json
{
  "session_id": "session_123",
  "response": {
    "answer": "Policy rule applies. [MEMORY]",
    "trace": [
      {
        "thought": "Processing order ORD000266",
        "action": "get_order_details",
        "action_input": "ORD000266",
        "observation": {
          "order_id": "ORD000266",
          "city": "Bengaluru",
          "payment_mode": "UPI",
          "promised_eta_min": 30,
          "actual_delivery_min": 134,
          "delay_min": 104,
          "order_value_inr": 406.0,
          "membership_level": "Gold"
        }
      },
      {
        "thought": "Checking compensation",
        "action": "check_delay_compensation",
        "action_input": "ORD000266",
        "observation": {
          "order_id": "ORD000266",
          "delay_min": 104,
          "compensation_inr": 100,
          "policy_id": "P01"
        }
      }
    ]
  },
  "answer": "Policy rule applies. [MEMORY]",
  "trace": [
    {
      "thought": "Processing order ORD000266",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Checking compensation",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    }
  ]
}
```

### Request 9: /ask (Invalid)

- **Endpoint**: /ask
- **Status**: 400
- **Response Time**: 3.32 ms

**Request JSON**:
```json
{
  "message": "",
  "session_id": "session_123"
}
```

**Response JSON**:
```json
{
  "detail": "Message cannot be empty"
}
```

## Batch Versus Real-Time Prediction

| Prediction mode | Number of orders | Total time | Average time per order |
|---|---|---|---|
| Real-time (100 calls) | 100 | 1117.40 ms | 11.17 ms |
| Batch (4000 orders) | 4000 | 34.98 ms | 0.0087 ms |

### Explanation

`predict_one()` fits live `/predict-risk` calls when a support agent checks a single delivered order (`11.17 ms` per call, mostly per-row DataFrame construction and validation overhead). `predict_batch()` runs `build_features()` and `XGBClassifier.predict_proba()` vectorized across all 4,000 rows in `34.98 ms` (`0.0087 ms` per order), making it roughly three orders of magnitude faster per order for offline scoring.
