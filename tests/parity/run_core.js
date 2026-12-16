// Runs the browser maths (the first <script> in docs/index.html) on JSON input.
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const m = html.match(/<script>([\s\S]*?)<\/script>/);
const JM = new Function(m[1] + '\nreturn JM;')();
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const a = JM.agreement(input.judge, input.human, { weights: input.weights || null, bootstrap: 0 });
const out = {
  kappa: a.kappa, percent: a.percentAgreement, n: a.n, warnings: a.warnings,
  position: input.position.length ? JM.positionBias(input.position) : null,
  consistency: input.consistency.length ? JM.selfConsistency(input.consistency) : null,
};
console.log(JSON.stringify(out));
