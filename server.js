const express = require('express');
const fs = require('fs');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 3000;

// parse JSON bodies (large limit for images)
app.use(express.json({ limit: '50mb' }));

// Serve static files from project directory (open http://localhost:3000)
app.use(express.static(__dirname));

const CAPTURED_DIR = path.join(__dirname, 'captured');
if (!fs.existsSync(CAPTURED_DIR)) fs.mkdirSync(CAPTURED_DIR, { recursive: true });

app.post('/save', (req, res) => {
  const { filename, dataURL } = req.body || {};
  if (!filename || !dataURL) return res.status(400).send('missing filename or dataURL');

  const m = dataURL.match(/^data:(.+);base64,(.+)$/);
  if (!m) return res.status(400).send('invalid dataURL');

  const base64 = m[2];
  const buffer = Buffer.from(base64, 'base64');
  const target = path.join(CAPTURED_DIR, filename);

  fs.writeFile(target, buffer, (err) => {
    if (err) {
      console.error('Failed to write', target, err);
      return res.status(500).send('write error');
    }
    console.log('Saved', filename, 'to', target);
    res.send('ok');
  });
});

app.listen(PORT, () => {
  console.log(`Photobooth save server running on http://localhost:${PORT}`);
  console.log('Captured folder:', CAPTURED_DIR);
});
