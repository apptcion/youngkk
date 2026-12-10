import express from 'express';

const app = express();
const PORT = process.env.PORT || 3000;

app.get('/todayQuestion', (req, res) => {
  res.send('Hello, World!'); //todo
});

app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});