import { useState, useRef, useCallback } from "react";

const VERSION = "1.2.0";
const SECTION_COLORS = {
  intro: "#6ee7f7", verse: "#a78bfa", "pre-chorus": "#fb923c",
  chorus: "#f472b6", bridge: "#34d399", outro: "#fbbf24",
  breakdown: "#60a5fa", instrumental: "#e879f9", hook: "#f87171",
  default: "#94a3b8",
};
function sectionColor(label) {
  const k = label?.toLowerCase().replace(/\s+\d+$/, "").trim();
  return SECTION_COLORS[k] || SECTION_COLORS.default;
}
function formatTime(sec) {
  if (sec == null) return "?";
  const m = Math.floor(sec / 60), s = Math.round(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

// ── Feature extraction ────────────────────────────────────────────────────────
async function extractFeatures(file, onProgress) {
  const arrayBuffer = await file.arrayBuffer();
  const Ctx = window.AudioContext || window.webkitAudioContext;
  const ctx = new Ctx();
  onProgress("Decoding audio…");
  const buf = await ctx.decodeAudioData(arrayBuffer);
  const sr = buf.sampleRate, ch = buf.getChannelData(0), duration = buf.duration;
  onProgress("Detecting tempo…");
  const bpm = detectBPM(ch, sr);
  onProgress("Analysing pitch…");
  const key = detectKey(ch, sr);
  onProgress("Mapping energy profile…");
  const energy = buildEnergyProfile(ch, sr);
  await ctx.close();
  return { bpm, key, energy, duration };
}
function detectBPM(ch, sr) {
  const win = Math.floor(sr * 0.01), energies = [];
  for (let i = 0; i + win < ch.length; i += win) {
    let e = 0; for (let j = 0; j < win; j++) e += ch[i+j]**2; energies.push(e/win);
  }
  const hist = 43, onsets = [];
  for (let i = hist; i < energies.length; i++) {
    const avg = energies.slice(i-hist,i).reduce((a,b)=>a+b,0)/hist;
    if (energies[i] > avg*1.5 && (onsets.length===0||i-onsets[onsets.length-1]>5)) onsets.push(i);
  }
  if (onsets.length < 4) return null;
  const intervals = [];
  for (let i = 1; i < Math.min(onsets.length,200); i++) intervals.push((onsets[i]-onsets[i-1])*0.01);
  const counts = {};
  for (const iv of intervals) { const b=Math.round(60/iv); if(b>=60&&b<=200) counts[b]=(counts[b]||0)+1; }
  const exp = {};
  for (const [bv,c] of Object.entries(counts)) {
    const n=parseInt(bv); exp[n]=(exp[n]||0)+c;
    if(n*2<=200) exp[n*2]=(exp[n*2]||0)+c*0.5;
    if(n/2>=60) exp[Math.round(n/2)]=(exp[Math.round(n/2)]||0)+c*0.5;
  }
  const best = Object.entries(exp).sort((a,b)=>b[1]-a[1])[0];
  return best ? parseInt(best[0]) : null;
}
function detectKey(ch, sr) {
  const notes=["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"], chroma=new Array(12).fill(0);
  const startSample=Math.floor(Math.max(0,(ch.length/2)-sr*15));
  const slice=ch.slice(startSample,startSample+Math.min(sr*30,ch.length-startSample));
  const freqStep=sr/slice.length;
  for (let midi=48;midi<=84;midi++) {
    const freq=440*Math.pow(2,(midi-69)/12), bin=Math.round(freq/freqStep);
    if (bin<slice.length/2) {
      let re=0,im=0; const omega=(2*Math.PI*bin)/slice.length, N=Math.min(4096,slice.length);
      for (let n=0;n<N;n++){re+=slice[n]*Math.cos(omega*n);im+=slice[n]*Math.sin(omega*n);}
      chroma[midi%12]+=Math.sqrt(re*re+im*im);
    }
  }
  const maj=[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88];
  const min=[6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17];
  let best=-Infinity,bestKey="C Major";
  for (let root=0;root<12;root++) {
    for (const [name,prof] of [["Major",maj],["Minor",min]]) {
      const rot=prof.map((_,i)=>prof[(i+12-root)%12]);
      const cm=chroma.reduce((a,b)=>a+b,0)/12, pm=rot.reduce((a,b)=>a+b,0)/12;
      let num=0,d1=0,d2=0;
      for(let i=0;i<12;i++){const dc=chroma[i]-cm,dp=rot[i]-pm;num+=dc*dp;d1+=dc*dc;d2+=dp*dp;}
      const r=d1&&d2?num/Math.sqrt(d1*d2):0;
      if(r>best){best=r;bestKey=`${notes[root]} ${name}`;}
    }
  }
  return bestKey;
}
function buildEnergyProfile(ch, sr) {
  const segLen=sr*4, segs=[];
  for (let i=0;i<ch.length;i+=segLen) {
    const seg=ch.slice(i,i+segLen); let rms=0;
    for (const s of seg) rms+=s*s;
    segs.push({t:Math.round(i/sr),e:Math.sqrt(rms/seg.length)});
  }
  const max=Math.max(...segs.map(s=>s.e))||1;
  return segs.map(s=>({t:s.t,e:parseFloat((s.e/max).toFixed(2))}));
}

// ── Ollama interpretation ─────────────────────────────────────────────────────
async function analyzeWithOllama(file, model, onProgress) {
  const { bpm, key, energy, duration } = await extractFeatures(file, onProgress);
  onProgress("Asking Ollama to interpret the data…");
  const totalSecs = Math.round(duration);
  const prompt = `You are an expert music analyst. Return ONLY a raw JSON object — no markdown, no explanation, no extra text.

JSON structure:
{"bpm":<integer>,"key":"<e.g. A Minor>","tempo":"<e.g. Moderate>","timeSignature":"<e.g. 4/4>","genre":"<best guess>","energy":"<Low|Medium|High>","sections":[{"label":"<e.g. Intro 1>","startTime":<seconds>,"endTime":<seconds>,"description":"<1 sentence>"}],"notes":"<1-2 sentences>"}

RULES:
1. sections MUST collectively span 0 to ${totalSecs} with no gaps and no overlaps.
2. The last section's endTime MUST equal ${totalSecs}.
3. You MUST produce between 4 and 10 sections (never just one).
4. Use the energy curve to find boundaries: a big rise or drop = new section.
5. Typical structure: Intro → Verse → Pre-Chorus → Chorus → Verse → Chorus → Bridge → Outro (adapt as needed).

Audio features:
- File: ${file.name}
- Duration: ${totalSecs}s
- Measured BPM: ${bpm ?? "unclear"}
- Detected key: ${key}
- Energy profile (one reading every 4 s, 0=silence 1=peak): ${JSON.stringify(energy)}

Think step by step: find the energy transitions, map them to section boundaries, then emit the JSON.`;
  const res = await fetch("http://localhost:11434/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      stream: false,
      messages: [{ role: "user", content: prompt }],
    }),
  });
  if (!res.ok) { const err=await res.json().catch(()=>({})); throw new Error(err?.error||`Ollama error ${res.status}`); }
  const data = await res.json();
  const text = data.message?.content || "";
  return JSON.parse(text.replace(/```json|```/g,"").trim());
}

// ── Export helpers ────────────────────────────────────────────────────────────
function buildMarkdown(result, fileName) {
  const sections = result.sections?.map(s =>
    `| ${s.label} | ${formatTime(s.startTime)} | ${formatTime(s.endTime)} | ${s.description || ""} |`
  ).join("\n") || "";
  return `# Audio Analysis: ${fileName}\n\n## Overview\n| Property | Value |\n|----------|-------|\n| BPM | ${result.bpm} |\n| Key | ${result.key} |\n| Time Signature | ${result.timeSignature || "—"} |\n| Tempo | ${result.tempo} |\n| Genre | ${result.genre || "—"} |\n| Energy | ${result.energy || "—"} |\n\n## Song Structure\n| Section | Start | End | Description |\n|---------|-------|-----|-------------|\n${sections}\n\n## Notes\n${result.notes || "—"}\n`;
}
function downloadMarkdown(result, fileName) {
  const blob = new Blob([buildMarkdown(result, fileName)], { type: "text/markdown" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = fileName.replace(/\.[^.]+$/,"") + "_analysis.md"; a.click();
}
async function downloadDocx(result, fileName) {
  await new Promise((resolve, reject) => {
    if (window.docx) return resolve();
    const s = document.createElement("script");
    s.src = "https://cdnjs.cloudflare.com/ajax/libs/docx/8.5.0/docx.umd.min.js";
    s.onload = resolve; s.onerror = reject; document.head.appendChild(s);
  });
  const { Document, Packer, Paragraph, Table, TableRow, TableCell, TextRun, HeadingLevel, WidthType, BorderStyle } = window.docx;
  const nb = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const cb = { top: nb, bottom: nb, left: nb, right: nb };
  const overviewRows = [["BPM",String(result.bpm||"—")],["Key",result.key||"—"],["Time Signature",result.timeSignature||"—"],["Tempo",result.tempo||"—"],["Genre",result.genre||"—"],["Energy",result.energy||"—"]]
    .map(([k,v]) => new TableRow({ children: [
      new TableCell({ children:[new Paragraph({children:[new TextRun({text:k,bold:true})]})], borders:cb }),
      new TableCell({ children:[new Paragraph(v)], borders:cb }),
    ]}));
  const sectionRows = (result.sections||[]).map(s => new TableRow({ children: [
    new TableCell({children:[new Paragraph(s.label)],borders:cb}),
    new TableCell({children:[new Paragraph(formatTime(s.startTime))],borders:cb}),
    new TableCell({children:[new Paragraph(formatTime(s.endTime))],borders:cb}),
    new TableCell({children:[new Paragraph(s.description||"")],borders:cb}),
  ]}));
  const doc = new Document({ sections:[{ children:[
    new Paragraph({text:`Audio Analysis: ${fileName}`,heading:HeadingLevel.HEADING_1}),
    new Paragraph({text:"Overview",heading:HeadingLevel.HEADING_2}),
    new Table({width:{size:100,type:WidthType.PERCENTAGE},rows:overviewRows}),
    new Paragraph(""),
    new Paragraph({text:"Song Structure",heading:HeadingLevel.HEADING_2}),
    new Table({width:{size:100,type:WidthType.PERCENTAGE},rows:[
      new TableRow({children:["Section","Start","End","Description"].map(h=>new TableCell({children:[new Paragraph({children:[new TextRun({text:h,bold:true})]})],borders:cb}))}),
      ...sectionRows
    ]}),
    new Paragraph(""),
    new Paragraph({text:"Notes",heading:HeadingLevel.HEADING_2}),
    new Paragraph(result.notes||"—"),
  ]}]});
  const blob = await Packer.toBlob(doc);
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = fileName.replace(/\.[^.]+$/,"") + "_analysis.docx"; a.click();
}
async function downloadPDF(result, fileName) {
  await new Promise((resolve, reject) => {
    if (window.jspdf) return resolve();
    const s = document.createElement("script");
    s.src = "https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js";
    s.onload = resolve; s.onerror = reject; document.head.appendChild(s);
  });
  await new Promise((resolve, reject) => {
    if (document.querySelector('[src*="autotable"]')) return resolve();
    const s = document.createElement("script");
    s.src = "https://cdnjs.cloudflare.com/ajax/libs/jspdf-autotable/3.8.2/jspdf.plugin.autotable.min.js";
    s.onload = resolve; s.onerror = reject; document.head.appendChild(s);
  });
  const { jsPDF } = window.jspdf;
  const doc = new jsPDF({ orientation:"portrait", unit:"mm", format:"a4" });
  const base = fileName.replace(/\.[^.]+$/,"");
  doc.setFont("helvetica","bold"); doc.setFontSize(18); doc.setTextColor(30,30,30);
  doc.text("Audio Analysis", 15, 20);
  doc.setFontSize(12); doc.setTextColor(80,80,80); doc.text(base, 15, 28);
  doc.setDrawColor(200,200,200); doc.line(15,32,195,32);
  doc.setFont("helvetica","bold"); doc.setFontSize(13); doc.setTextColor(30,30,30); doc.text("Overview", 15, 40);
  doc.autoTable({ startY:44, head:[["Property","Value"]], body:[["BPM",String(result.bpm||"—")],["Key",result.key||"—"],["Time Signature",result.timeSignature||"—"],["Tempo",result.tempo||"—"],["Genre",result.genre||"—"],["Energy",result.energy||"—"]], styles:{fontSize:10,cellPadding:3}, headStyles:{fillColor:[80,50,120],textColor:255}, alternateRowStyles:{fillColor:[245,242,255]}, margin:{left:15,right:15} });
  const y1 = doc.lastAutoTable.finalY + 10;
  doc.setFont("helvetica","bold"); doc.setFontSize(13); doc.setTextColor(30,30,30); doc.text("Song Structure", 15, y1);
  doc.autoTable({ startY:y1+4, head:[["Section","Start","End","Description"]], body:(result.sections||[]).map(s=>[s.label,formatTime(s.startTime),formatTime(s.endTime),s.description||""]), styles:{fontSize:9,cellPadding:3}, headStyles:{fillColor:[80,50,120],textColor:255}, alternateRowStyles:{fillColor:[245,242,255]}, columnStyles:{3:{cellWidth:80}}, margin:{left:15,right:15} });
  const y2 = doc.lastAutoTable.finalY + 10;
  doc.setFont("helvetica","bold"); doc.setFontSize(13); doc.setTextColor(30,30,30); doc.text("Notes", 15, y2);
  doc.setFont("helvetica","normal"); doc.setFontSize(10); doc.setTextColor(60,60,60);
  doc.text(doc.splitTextToSize(result.notes||"—", 175), 15, y2+7);
  doc.save(base + "_analysis.pdf");
}

// ── UI Components ─────────────────────────────────────────────────────────────
function ModelInput({ model, onChange }) {
  return (
    <div style={{display:"flex",alignItems:"center",gap:10,padding:"14px 18px",background:"rgba(255,255,255,0.03)",border:"1px solid rgba(255,255,255,0.09)",borderRadius:14}}>
      <span style={{color:"#64748b",fontSize:11,fontFamily:"'Space Mono',monospace",letterSpacing:1,textTransform:"uppercase",whiteSpace:"nowrap"}}>Ollama Model</span>
      <input
        type="text"
        placeholder="llama3.2"
        value={model}
        onChange={e => onChange(e.target.value)}
        style={{flex:1,background:"rgba(255,255,255,0.05)",border:"1px solid rgba(255,255,255,0.1)",borderRadius:8,color:"#e2e8f0",fontFamily:"'Space Mono',monospace",fontSize:12,padding:"8px 12px",outline:"none"}}
      />
    </div>
  );
}
function StatCard({ label, value, sub }) {
  return (
    <div style={{background:"rgba(255,255,255,0.04)",border:"1px solid rgba(255,255,255,0.09)",borderRadius:16,padding:"20px 22px",flex:1,minWidth:130}}>
      <div style={{color:"#94a3b8",fontSize:11,fontFamily:"'Space Mono',monospace",letterSpacing:2,textTransform:"uppercase",marginBottom:8}}>{label}</div>
      <div style={{color:"#f1f5f9",fontSize:28,fontWeight:700,fontFamily:"'Syne',sans-serif",lineHeight:1}}>{value||"—"}</div>
      {sub && <div style={{color:"#64748b",fontSize:11,marginTop:6}}>{sub}</div>}
    </div>
  );
}
function SectionTimeline({ sections, duration, onSeek }) {
  if (!sections?.length) return null;
  return (
    <div>
      <div style={{display:"flex",height:14,borderRadius:7,overflow:"hidden",marginBottom:16}}>
        {sections.map((s,i) => {
          const w = duration ? ((s.endTime-s.startTime)/duration)*100 : 100/sections.length;
          return <div key={i} title={`${s.label}: ${formatTime(s.startTime)}–${formatTime(s.endTime)} · click to play`}
            onClick={() => onSeek(s.startTime)}
            style={{width:`${w}%`,background:sectionColor(s.label),opacity:0.85,cursor:"pointer",transition:"opacity .2s"}}
            onMouseEnter={e=>e.target.style.opacity=1} onMouseLeave={e=>e.target.style.opacity=0.85} />;
        })}
      </div>
      <div style={{display:"flex",flexWrap:"wrap",gap:10}}>
        {sections.map((s,i) => (
          <div key={i} onClick={() => onSeek(s.startTime)}
            style={{display:"flex",alignItems:"flex-start",gap:8,background:"rgba(255,255,255,0.04)",border:"1px solid rgba(255,255,255,0.08)",borderRadius:10,padding:"10px 14px",flex:"1 1 160px",minWidth:160,cursor:"pointer",transition:"background .15s"}}
            onMouseEnter={e=>e.currentTarget.style.background="rgba(255,255,255,0.08)"}
            onMouseLeave={e=>e.currentTarget.style.background="rgba(255,255,255,0.04)"}>
            <div style={{width:10,height:10,borderRadius:"50%",background:sectionColor(s.label),marginTop:3,flexShrink:0}} />
            <div>
              <div style={{color:"#e2e8f0",fontWeight:600,fontFamily:"'Syne',sans-serif",fontSize:14}}>{s.label}</div>
              <div style={{color:"#64748b",fontSize:11,fontFamily:"'Space Mono',monospace",marginTop:2}}>{formatTime(s.startTime)} – {formatTime(s.endTime)}</div>
              {s.description && <div style={{color:"#475569",fontSize:12,marginTop:4,lineHeight:1.5}}>{s.description}</div>}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
function WaveformBars({ active }) {
  return (
    <div style={{display:"flex",alignItems:"center",gap:3,height:28}}>
      <style>{`@keyframes wb{from{height:5px;opacity:.4}to{height:26px;opacity:1}}`}</style>
      {[...Array(7)].map((_,i) => (
        <div key={i} style={{width:4,borderRadius:2,background:"#f472b6",height:active?undefined:7,minHeight:4,animation:active?`wb .8s ease-in-out ${i*0.11}s infinite alternate`:"none"}} />
      ))}
    </div>
  );
}
function ExportBar({ result, fileName }) {
  const [exporting, setExporting] = useState(null);
  const run = async (fmt, fn) => {
    setExporting(fmt);
    try { await fn(); } catch(e) { alert("Export failed: " + e.message); }
    finally { setExporting(null); }
  };
  const base = fileName?.replace(/\.[^.]+$/,"") || "analysis";
  const Btn = ({ fmt, icon, label, fn }) => (
    <button onClick={() => run(fmt, fn)} disabled={!!exporting}
      style={{display:"flex",alignItems:"center",gap:7,background:exporting===fmt?"rgba(255,255,255,0.06)":"rgba(255,255,255,0.08)",border:"1px solid rgba(255,255,255,0.12)",borderRadius:10,color:exporting===fmt?"#64748b":"#e2e8f0",fontFamily:"'Space Mono',monospace",fontSize:12,padding:"9px 16px",cursor:exporting?"not-allowed":"pointer",transition:"all .2s"}}>
      <span style={{fontSize:15}}>{exporting===fmt?"⏳":icon}</span>
      <span>{exporting===fmt?"Exporting…":label}</span>
    </button>
  );
  return (
    <div style={{display:"flex",alignItems:"center",gap:10,flexWrap:"wrap",padding:"16px 20px",background:"rgba(255,255,255,0.02)",border:"1px solid rgba(255,255,255,0.07)",borderRadius:14}}>
      <span style={{color:"#475569",fontSize:11,fontFamily:"'Space Mono',monospace",letterSpacing:1,textTransform:"uppercase",marginRight:4}}>Export</span>
      <Btn fmt="md" icon="📄" label="Markdown" fn={() => downloadMarkdown(result, base)} />
      <Btn fmt="docx" icon="📝" label="Word Doc" fn={() => downloadDocx(result, base)} />
      <Btn fmt="pdf" icon="📑" label="PDF" fn={() => downloadPDF(result, base)} />
    </div>
  );
}
function AboutModal({ onClose }) {
  return (
    <div style={{position:"fixed",inset:0,background:"rgba(0,0,0,0.75)",display:"flex",alignItems:"center",justifyContent:"center",zIndex:1000}} onClick={onClose}>
      <div style={{background:"#0f172a",border:"1px solid rgba(255,255,255,0.12)",borderRadius:20,padding:"36px 40px",maxWidth:380,width:"90%",textAlign:"center"}} onClick={e=>e.stopPropagation()}>
        <div style={{width:52,height:52,borderRadius:14,background:"linear-gradient(135deg,#f472b6,#a78bfa)",display:"flex",alignItems:"center",justifyContent:"center",fontSize:24,margin:"0 auto 16px"}}>🎵</div>
        <div style={{fontFamily:"'Syne',sans-serif",fontSize:22,fontWeight:800,color:"#f1f5f9",marginBottom:4}}>Audio Analyzer</div>
        <div style={{fontFamily:"'Space Mono',monospace",fontSize:12,color:"#a78bfa",marginBottom:20,letterSpacing:1}}>v{VERSION}</div>
        <div style={{color:"#64748b",fontSize:12,lineHeight:1.7,fontFamily:"'Space Mono',monospace",marginBottom:24}}>
          Detects BPM, key, tempo and song structure using the Web Audio API and Ollama. Supports MP3, WAV, M4A, FLAC and OGG.
        </div>
        <div style={{borderTop:"1px solid rgba(255,255,255,0.07)",paddingTop:16,display:"flex",flexDirection:"column",gap:6}}>
          {[["BPM Detection","Energy-based onset analysis"],["Key Detection","Krumhansl-Schmuckler profiles"],["Structure Mapping","Ollama AI interpretation"],["Export","Markdown, Word, PDF"]].map(([f,d])=>(
            <div key={f} style={{display:"flex",justifyContent:"space-between",fontSize:11,fontFamily:"'Space Mono',monospace"}}>
              <span style={{color:"#94a3b8"}}>{f}</span><span style={{color:"#475569"}}>{d}</span>
            </div>
          ))}
        </div>
        <button onClick={onClose} style={{marginTop:24,background:"rgba(167,139,250,0.15)",border:"1px solid rgba(167,139,250,0.3)",borderRadius:10,color:"#a78bfa",fontFamily:"'Space Mono',monospace",fontSize:12,padding:"10px 28px",cursor:"pointer"}}>
          Close
        </button>
      </div>
    </div>
  );
}

// ── Main ──────────────────────────────────────────────────────────────────────
export default function AudioAnalyzer() {
  const [model, setModel] = useState("llama3.2");
  const [file, setFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [status, setStatus] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [duration, setDuration] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [showAbout, setShowAbout] = useState(false);
  const audioRef = useRef(null);
  const fileInputRef = useRef(null);
  const handleFile = useCallback((f) => {
    if (!f) return;
    setFile(f); setResult(null); setError(null);
    setAudioUrl(URL.createObjectURL(f));
  }, []);
  const handleDrop = (e) => {
    e.preventDefault(); setDragOver(false);
    const f = e.dataTransfer.files[0];
    if (f && f.type.startsWith("audio/")) handleFile(f);
  };
  const togglePlay = () => {
    if (!audioRef.current) return;
    if (isPlaying) { audioRef.current.pause(); setIsPlaying(false); }
    else { audioRef.current.play(); setIsPlaying(true); }
  };
  const handleSeek = (startTime) => {
    if (!audioRef.current) return;
    audioRef.current.currentTime = startTime;
    audioRef.current.play();
    setIsPlaying(true);
  };
  const handleAnalyze = async () => {
    if (!file) return;
    if (!model.trim()) { setError("Please enter an Ollama model name above."); return; }
    setAnalyzing(true); setError(null); setResult(null); setStatus("");
    try { const data = await analyzeWithOllama(file, model.trim(), setStatus); setResult(data); }
    catch (e) { setError(e.message || "Analysis failed"); }
    finally { setAnalyzing(false); setStatus(""); }
  };
  return (
    <div style={{minHeight:"100vh",background:"#080c14",fontFamily:"'Space Mono',monospace",color:"#e2e8f0",padding:"40px 24px"}}>
      <link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet" />
      {showAbout && <AboutModal onClose={() => setShowAbout(false)} />}
      <div style={{maxWidth:780,margin:"0 auto 36px"}}>
        <div style={{display:"flex",alignItems:"center",justifyContent:"space-between"}}>
          <div style={{display:"flex",alignItems:"center",gap:12}}>
            <div style={{width:40,height:40,borderRadius:12,background:"linear-gradient(135deg,#f472b6,#a78bfa)",display:"flex",alignItems:"center",justifyContent:"center",fontSize:20}}>🎵</div>
            <div>
              <h1 style={{fontFamily:"'Syne',sans-serif",fontSize:26,fontWeight:800,margin:0,lineHeight:1}}>Audio Analyzer</h1>
              <p style={{color:"#475569",fontSize:12,margin:"4px 0 0"}}>Upload · Detect BPM, key & tempo · Map structure · Export</p>
            </div>
          </div>
          <button onClick={() => setShowAbout(true)}
            style={{display:"flex",alignItems:"center",gap:6,background:"rgba(255,255,255,0.04)",border:"1px solid rgba(255,255,255,0.09)",borderRadius:10,color:"#64748b",fontFamily:"'Space Mono',monospace",fontSize:11,padding:"8px 14px",cursor:"pointer",letterSpacing:1,transition:"all .2s"}}
            onMouseEnter={e=>{e.currentTarget.style.color="#a78bfa";e.currentTarget.style.borderColor="rgba(167,139,250,0.3)";}}
            onMouseLeave={e=>{e.currentTarget.style.color="#64748b";e.currentTarget.style.borderColor="rgba(255,255,255,0.09)";}}>
            ℹ About
          </button>
        </div>
      </div>
      <div style={{maxWidth:780,margin:"0 auto",display:"flex",flexDirection:"column",gap:18}}>
        <ModelInput model={model} onChange={setModel} />
        <div onDragOver={e=>{e.preventDefault();setDragOver(true);}} onDragLeave={()=>setDragOver(false)} onDrop={handleDrop} onClick={()=>fileInputRef.current?.click()}
          style={{border:`2px dashed ${dragOver?"#f472b6":file?"#a78bfa":"#1e293b"}`,borderRadius:20,padding:"34px 24px",textAlign:"center",cursor:"pointer",background:dragOver?"rgba(244,114,182,0.05)":"rgba(255,255,255,0.02)",transition:"all .2s"}}>
          <input ref={fileInputRef} type="file" accept="audio/*" style={{display:"none"}} onChange={e=>handleFile(e.target.files[0])} />
          <div style={{fontSize:34,marginBottom:10}}>🎧</div>
          {file ? (
            <><div style={{color:"#e2e8f0",fontFamily:"'Syne',sans-serif",fontWeight:700,fontSize:16}}>{file.name}</div>
            <div style={{color:"#475569",fontSize:12,marginTop:4}}>{(file.size/1024/1024).toFixed(2)} MB · click to change</div></>
          ) : (
            <><div style={{color:"#94a3b8",fontFamily:"'Syne',sans-serif",fontWeight:600,fontSize:15}}>Drop an audio file here</div>
            <div style={{color:"#334155",fontSize:12,marginTop:4}}>MP3, WAV, M4A, FLAC, OGG</div></>
          )}
        </div>
        {audioUrl && (
          <div style={{background:"rgba(255,255,255,0.03)",border:"1px solid rgba(255,255,255,0.08)",borderRadius:16,padding:"14px 18px",display:"flex",alignItems:"center",gap:14}}>
            <button onClick={togglePlay} style={{width:44,height:44,borderRadius:"50%",background:"linear-gradient(135deg,#f472b6,#a78bfa)",border:"none",cursor:"pointer",fontSize:18,display:"flex",alignItems:"center",justifyContent:"center",flexShrink:0}}>
              {isPlaying?"⏸":"▶"}
            </button>
            <WaveformBars active={isPlaying} />
            <audio ref={audioRef} src={audioUrl} onEnded={()=>setIsPlaying(false)} onLoadedMetadata={e=>setDuration(e.target.duration)} style={{display:"none"}} />
            <div style={{color:"#475569",fontSize:12,flex:1}}>{duration?formatTime(duration):"Loading…"}</div>
            <button onClick={handleAnalyze} disabled={analyzing}
              style={{background:analyzing?"rgba(167,139,250,0.15)":"linear-gradient(135deg,#a78bfa,#6ee7b7)",border:"none",borderRadius:10,color:analyzing?"#64748b":"#080c14",fontFamily:"'Syne',sans-serif",fontWeight:700,fontSize:13,padding:"10px 22px",cursor:analyzing?"not-allowed":"pointer",whiteSpace:"nowrap",transition:"all .2s"}}>
              {analyzing?"Analysing…":"Analyze Track"}
            </button>
          </div>
        )}
        {analyzing && (
          <div style={{display:"flex",alignItems:"center",gap:14,padding:"18px 22px",background:"rgba(167,139,250,0.06)",border:"1px solid rgba(167,139,250,0.15)",borderRadius:14}}>
            <style>{`@keyframes spin{to{transform:rotate(360deg)}}`}</style>
            <div style={{width:18,height:18,borderRadius:"50%",border:"2px solid transparent",borderTop:"2px solid #a78bfa",animation:"spin .7s linear infinite",flexShrink:0}} />
            <div style={{color:"#94a3b8",fontSize:13}}>{status||"Processing…"}</div>
          </div>
        )}
        {error && <div style={{background:"rgba(248,113,113,0.08)",border:"1px solid rgba(248,113,113,0.2)",borderRadius:14,padding:"14px 18px",color:"#f87171",fontSize:13}}>⚠ {error}</div>}
        {result && (
          <div style={{display:"flex",flexDirection:"column",gap:16}}>
            <style>{`@keyframes fadeUp{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:translateY(0)}}`}</style>
            <div style={{display:"flex",gap:12,flexWrap:"wrap",animation:"fadeUp .4s ease"}}>
              <StatCard label="BPM" value={result.bpm} sub="beats per minute" />
              <StatCard label="Key" value={result.key} sub={result.timeSignature||""} />
              <StatCard label="Tempo" value={result.tempo} sub={result.energy?`Energy: ${result.energy}`:""} />
              {result.genre && <StatCard label="Genre" value={result.genre} />}
            </div>
            {result.sections?.length > 0 && (
              <div style={{background:"rgba(255,255,255,0.03)",border:"1px solid rgba(255,255,255,0.08)",borderRadius:20,padding:"22px",animation:"fadeUp .5s ease"}}>
                <div style={{color:"#64748b",fontSize:11,letterSpacing:2,textTransform:"uppercase",marginBottom:16}}>Song Structure</div>
                <SectionTimeline sections={result.sections} duration={duration} onSeek={handleSeek} />
              </div>
            )}
            {result.notes && (
              <div style={{background:"rgba(110,231,247,0.05)",border:"1px solid rgba(110,231,247,0.12)",borderRadius:14,padding:"14px 18px",color:"#94a3b8",fontSize:13,fontStyle:"italic",lineHeight:1.7,animation:"fadeUp .6s ease"}}>
                💡 {result.notes}
              </div>
            )}
            <div style={{animation:"fadeUp .7s ease"}}>
              <ExportBar result={result} fileName={file?.name||"analysis"} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
