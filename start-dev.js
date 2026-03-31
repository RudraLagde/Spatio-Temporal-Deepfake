const { spawn } = require('child_process');
const path = require('path');

// Start backend
console.log('Starting backend server...');
const backend = spawn('python', ['-m', 'uvicorn', 'main:app', '--host', '0.0.0.0', '--port', '8000'], {
  cwd: path.join(__dirname, 'backend'),
  stdio: 'inherit'
});

backend.on('error', (err) => {
  console.error('Failed to start backend:', err);
});

// Start frontend after a delay
setTimeout(() => {
  console.log('Starting frontend development server...');
  const frontend = spawn('npx', ['vite'], {
    cwd: __dirname,
    stdio: 'inherit'
  });

  frontend.on('error', (err) => {
    console.error('Failed to start frontend:', err);
  });
}, 2000); // Wait 2 seconds for backend to start