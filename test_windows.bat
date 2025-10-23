@echo off
chcp 65001 > nul
echo 开始测试智能助手API...
echo ========================================

echo.
echo 1. 测试健康检查...
curl -s "http://localhost:8000/health"
echo.
echo.

echo 2. 获取可用模板...
curl -s "http://localhost:8000/templates/available"
echo.
echo.

echo 3. 测试创意模板...
curl -s -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d "{\"message\": \"请描述一个未来的城市\", \"template\": \"creative\"}"
echo.
echo.

echo 4. 测试编程模板...
curl -s -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d "{\"message\": \"用Python写一个快速排序算法\", \"template\": \"code\"}"
echo.
echo.

echo 5. 测试专业模板...
curl -s -X POST "http://localhost:8000/chat" -H "Content-Type: application/json" -d "{\"message\": \"请解释人工智能的基本原理\", \"template\": \"professional\"}"
echo.
echo.

echo 测试完成！
pause