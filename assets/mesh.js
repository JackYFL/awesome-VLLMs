// A static projection of a wavy surface, drawn at native display resolution.
(() => {
  const canvas = document.querySelector('#mesh');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  function draw() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = Math.min(devicePixelRatio || 1, 3);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    ctx.scale(width * ratio / 940, height * ratio / 240);
    const tau = Math.PI * 2;
    function point(u, v) {
      const x = 1010 * u + 135 * v - 96;
      const y = 128 + 100 * v - (56 + 27 * v) * Math.sin((u * 1.30 + .29 * v - .44) * tau)
        + 25 * Math.cos(2.08 * tau * u - 2.4 * v) - 44 * u;
      return [x, y];
    }
    const ink = ctx.createLinearGradient(90, 100, 936, 25);
    ['#789EFF', '#3E86FA', '#215BE8', '#6551F4', '#4180F8', '#5CBCE7'].forEach((c,i) => ink.addColorStop(i / 5,c));
    ctx.strokeStyle = ink;
    ctx.fillStyle = ink;
    ctx.lineWidth = 0.68;
    function line(n, sample, opacity) {
      ctx.beginPath();
      for (let j=0;j<=n;j++) ctx.lineTo(...sample(j/n));
      ctx.globalAlpha = opacity;
      ctx.stroke();
    }
    for (let j=0;j<=64;j++) {
      const v=j/64;
      line(168, t=>point(t,v), .21 + .24 * (1-v));
    }
    for (let j=0;j<=120;j++) line(72, v=>point(j/120,v), .14);
    for (let i=0;i<=120;i++) {
      for (let j=0;j<=32;j++) {
        const [x,y] = point(i/120,j/32);
        ctx.globalAlpha=.5 + .46 * (1-j/32);
        ctx.beginPath();
        ctx.arc(x,y,.92+.32*Math.sin(i/24)+.23*Math.cos(j/8),0,tau);
        ctx.fill();
      }
    }
    for (let i=0;i<135;i++) {
      const x=130+((i*173.3)%813), y=8+((i*i*12.183)%230);
      ctx.globalAlpha=.22+(.25*Math.sin(i)**2);
      ctx.beginPath(); ctx.arc(x,y,.55+i%4*.22,0,tau);ctx.fill();
    }
    for (const [i,j] of [[47,12],[54,24],[61,14],[67,5],[77,17],[86,27],[91,12],[99,21],[108,6]]) {
      const [x,y]=point(i/120,j/32);
      ctx.globalAlpha=.18;
      ctx.beginPath();ctx.arc(x,y,8,0,tau);ctx.fill();
      ctx.globalAlpha=1;ctx.beginPath();ctx.arc(x,y,3.6,0,tau);ctx.fill();
      ctx.strokeStyle='white';ctx.lineWidth=1.3;ctx.stroke();
    }
  }
  new ResizeObserver(draw).observe(canvas);
})();
