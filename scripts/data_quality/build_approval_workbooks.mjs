import fs from "node:fs/promises";
import { FileBlob, SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const dir = process.argv[2];
const source = JSON.parse(await fs.readFile(dir + "/source_evidence.json", "utf8"));
const notes = [
  "Same exposed narrow strip; check for separate layers.",
  "Near-identical carton corner; verify intended instance.",
  "Same narrow visible sliver; ownership is unclear.",
  "Near-identical contour on a transparent packet.",
  "Stacked cartons; outlines could describe distinct layers.",
  "Near-identical reflective patch; ownership needs confirmation.",
  "Ring versus filled disk; verify object, hole, or tote feature.",
  "Matching triangular sliver beside an occluder.",
  "Dark packaging; decide whether white circle is a separate region.",
  "Carton contours differ around the internal label area.",
  "Layered packaging; confirm which pixels belong to each item.",
  "Contours disagree along the occluding carton edge.",
];

async function build(name, titleText, rows, chooser, file) {
  const wb = Workbook.create();
  const sh = wb.worksheets.add(name);
  const last = 6 + rows.length;
  sh.showGridLines = false;
  const grid = sh.getRange("A2:J" + last);
  grid.format.font = {name:"Helvetica Neue",size:10,color:"#233B50"};
  grid.format.verticalAlignment = "center";
  sh.getRange("A2:A" + last).format.columnWidth = 2.83203125;
  sh.getRange("B2").values = [[titleText]];
  sh.getRange("B2").format.font = {name:"Helvetica Neue",size:14,bold:true};
  sh.getRange("B2:J2").format.borders = {bottom:{style:"thin",color:"#9DB9C9"}};
  sh.getRange("B3").values = [[name]];
  sh.getRange("A5").values = [["x"]];
  sh.getRange("A5").format.font = {color:"#9DB9C9"};
  sh.getRange("B5").values = [[
    chooser === "train" ? "Proposed only. Equal source geometry is verified." :
       "Validation unchanged. Select a decision only after reviewing evidence."
  ]];
  sh.getRange("B5").format.font = {italic:true};
  sh.getRange("B6:J6").values = [[
    "Pair", "Source JPEG", chooser === "train" ? "Retain ID" : "Annotation A",
    chooser === "train" ? "Proposed omit ID" : "Annotation B",
    "COCO box x/y/w/h", "Mask IoU", "Finding and recommendation", "Review decision", "Reviewer notes"
  ]];
  const header = sh.getRange("B6:J6");
  header.format.fill = "#F2F2F2";
  header.format.font = {bold:true,name:"Helvetica Neue",size:10,color:"#233B50"};
  header.format.horizontalAlignment = "center";
  header.format.rowHeight = 14;
  sh.getRange("B7:J"+last).values = rows;
  const widths = [8,22,14,19,27,11,53,24,30];
  for(let i=0;i<widths.length;i++) sh.getRangeByIndexes(5,i+1,last-5,1).format.columnWidth=widths[i];
  sh.getRange("B7:J"+last).format.rowHeight = chooser === "train" ? 26 : 31;
  sh.getRange("H7:J"+last).format.wrapText = true;
  sh.getRange("G7:G"+last).setNumberFormat("0.000");
  const input = sh.getRange("I7:J"+last);
  input.format.fill = "#FFF3CE";
  sh.getRange("I7:I"+last).dataValidation = {rule:{type:"list",values: chooser==="train" ?
    ["Pending","Approve proposal","Retain both","Needs review"] :
    ["Pending","Duplicate","Distinct instances","Annotation error","Unresolved"]}};
  sh.freezePanes.freezeRows(6);
  wb.recalculate();
  const path = dir+"/"+file+".xlsx";
  console.log("Exporting", file);
  await (await SpreadsheetFile.exportXlsx(wb)).save(path);
  const check = await SpreadsheetFile.importXlsx(await FileBlob.load(path));
  const saved = check.worksheets.getItem(name).getRange("B7:J"+last).values;
  if (JSON.stringify(saved) !== JSON.stringify(rows)) throw new Error("Saved values differ: "+file);
  console.log(file, saved.length, "verified rows");
  return {wb, name, file};
}

const training = await build("Suppression decisions","Review proposed training suppressions", source.train.map(row=>[
  row.pair,row.image,String(row.retain),String(row.proposed_suppress),row.boxes[0].join(", "),
  row.mask_iou,"Exact native geometry. Propose one visible target.","Pending",null
]),"train","training_suppression_decisions");
const validation = await build("Validation decisions","Adjudicate disputed validation masks",source.validation.map((row,i)=>[
  row.pair,row.source,...row.annotation_ids.map(String),row.bbox_a.join(", "),row.recalculated_iou,
  notes[i],"Pending",null
]),"val","validation_adjudication");
for (const {wb,name,file} of [training,validation]) {
  const preview = await wb.render({sheetName:name,range:"A1:J11",scale:1,format:"png"});
  await fs.writeFile(dir+"/"+file+".preview.png",new Uint8Array(await preview.arrayBuffer()));
}
