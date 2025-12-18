# Update IP address in .env file
$envFile = "C:\Users\krish\Downloads\ml_project\ml_project\.env"
$content = Get-Content $envFile
$content = $content -replace '3\.236\.207\.46', '3.238.99.201'
$content | Set-Content $envFile
Write-Host "Updated .env file with new IP: 3.238.99.201"
