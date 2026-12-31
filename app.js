"use strict";
const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString("en-US", {maximumFractionDigits: 2});

function predict(row) {
  const {category, category_count, customer_count: n, product_count: k} = row;
  const cm = salesModel.categories[category];
  const customer = n ? row.customer_mean : salesModel.mean;
  const product = k ? row.product_mean : cm;
  const features = {category, category_count, category_mean:cm,
    customer_count:n, customer_mean:customer, product_count:k, product_mean:product,
    customer_adjusted:(customer*n + 5*salesModel.mean)/(n+5),
    product_adjusted:(product*k + 3*cm)/(k+3)};
  const x = salesModel.fields.map(key => Math.fround(features[key]));
  if (!x.every(Number.isFinite)) throw Error("Missing feature");
  let value = salesModel.base;
  for (let node of salesModel.trees) {
    while (Array.isArray(node)) {
      const [key, threshold, left, right] = node;
      node = x[key] < Math.fround(threshold) ? left : right;
    }
    value = Math.fround(value + Math.fround(node));
  }
  return Math.max(0, value);
}

function product() {
  return salesModel.catalog[$("category").value][$("item").value] ||
    {count:0, categories:1, mean:0};
}

function products() {
  const items = salesModel.catalog[$("category").value];
  $("item").replaceChildren(...items.map((p,i) => new Option(p.id, i)), new Option("New product", "new"));
  historyNote();
}

function historyNote() {
  const p = product();
  $("history").textContent = p.count ?
    fmt(p.count) + " reference purchases · Average spend " + fmt(p.mean) :
    "New product · Uses the primary category average as a starting point.";
}

function clearOutput() {
  $("spend").disabled = $("orders").valueAsNumber === 0;
  for (const id of ["price","sales","units"]) $(id).textContent = "—";
  $("summary").textContent = "Select Predict sales to update.";
  $("bars").replaceChildren();
}

function calculate() {
  if (!$("form").reportValidity()) return;
  const p = product(), category = Number($("category").value);
  const value = predict({category, category_count:p.categories, customer_count:$("orders").valueAsNumber,
    customer_mean:$("spend").valueAsNumber, product_count:p.count, product_mean:p.mean});
  const volume = $("volume").valueAsNumber;
  $("sales").textContent = fmt(value * volume);
  $("summary").textContent = "Purchase units across this scenario";
  $("price").textContent = fmt(value);
  $("units").textContent = fmt(volume);
  const amounts = [["Model estimate",value],["Category average",salesModel.categories[category]],
                   ["Overall average",salesModel.mean]];
  const max = Math.max(...amounts.map(pair => pair[1]));
  $("bars").replaceChildren();
  for (const [label, amount] of amounts) {
    const line = document.createElement("div");
    line.className = "line";
    const number = document.createElement("b");
    number.textContent = fmt(amount);
    line.append(label,number);
    const track = document.createElement("div");
    track.className = "track";
    const bar = document.createElement("i");
    bar.style.width = (100*amount/max) + "%";
    track.append(bar);
    $("bars").append(line,track);
  }
}

for (const key of Object.keys(salesModel.catalog)) {
  $("category").add(new Option("Category " + key, key));
}
$("category").onchange = () => { products(); clearOutput(); };
$("item").onchange = () => { historyNote(); clearOutput(); };
$("form").oninput = clearOutput;
$("form").onsubmit = event => {
  event.preventDefault();
  calculate();
  if (innerWidth <= 910) $("sales").scrollIntoView({block:"center"});
};
$("newUser").onclick = () => { $("orders").value = 0; clearOutput(); };
$("repeat").onclick = () => {
  $("orders").value = 25;
  $("spend").value = 10000;
  clearOutput();
};
function reset() {
  $("form").reset();
  $("category").value = "1";
  products();
  clearOutput();
  calculate();
}
$("defaults").onclick = reset;
$("rows").textContent = fmt(salesModel.metrics.test);
$("mae").textContent = fmt(salesModel.metrics.mae);
$("r2").textContent = salesModel.metrics.r2.toFixed(3);
reset();
