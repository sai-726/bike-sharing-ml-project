$body = @'
[{
  "season": 1,
  "yr": 0,
  "mnth": 1,
  "hr": 12,
  "holiday": 0,
  "weekday": 1,
  "workingday": 1,
  "weathersit": 1,
  "temp": 0.5,
  "atemp": 0.48,
  "hum": 0.6,
  "windspeed": 0.2
}]
'@

$response = Invoke-RestMethod -Uri "http://127.0.0.1:8001/predict_model2" -Method POST -Body $body -ContentType "application/json"
$response | ConvertTo-Json -Depth 10
