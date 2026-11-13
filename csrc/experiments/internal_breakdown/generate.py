"""Generate independent current-source diagnostics; never rewrite production kernels.

Archive #145/#157/#164/#172 and D.4: all original arithmetic, DMA handoffs,
status domains and guard sources remain intact. Extra completion scopes alter
overlap deliberately. Generated sources bind their input SHA and scope map.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
EXTRA = ",GM_ADDR diagTicks,GM_ADDR diagSelector,int64_t diagNode"
HOST_EXTRA = ",void* diagTicks,void* diagSelector,int64_t diagNode"
CALL_EXTRA = ",static_cast<uint8_t*>(diagTicks),static_cast<uint8_t*>(diagSelector),diagNode"


def masked(text):
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
                  lambda m: "".join("\n" if c == "\n" else " " for c in m[0]), text, flags=re.S)


def closing(text, start, left="(", right=")"):
    clean = masked(text)
    depth = 0
    for pos in range(start, len(text)):
        if clean[pos] == left:
            depth += 1
        elif clean[pos] == right:
            depth -= 1
            if depth == 0:
                return pos
    raise ValueError(f"unbalanced {left} at {start}")


def insert_calls(text, pattern, extra):
    locations = [closing(text, m.end()-1) for m in re.finditer(pattern, masked(text))]
    for pos in reversed(locations):
        text = text[:pos] + extra + text[pos:]
    return text


def function(text, name):
    match = re.search(r"\bvoid\s+" + name + r"\s*\(", masked(text))
    if not match:
        raise ValueError(f"missing host function {name}")
    begin = text.rfind("\n", 0, match.start()) + 1
    preceding = text[text.rfind("\n", 0, begin-1)+1:begin]
    if preceding.startswith("template"):
        begin -= len(preceding)
    brace = text.index("{", closing(text, match.end()-1))
    return begin, closing(text, brace, "{", "}") + 1


def scope_functions(text, scopes):
    applied = []
    pattern = r"__aicore__\s+(?:inline\s+)?[\w:<>]+\s+(\w+)\s*\("
    inserts = []
    for match in re.finditer(pattern, masked(text)):
        name = match[1]
        if name not in scopes:
            continue
        end = closing(text, match.end()-1)
        brace = text.find("{", end)
        if brace < 0:
            raise ValueError("missing device function body")
        phase, drain = scopes[name]
        inserts.append((brace+1, f"\n    oscar_internal::Scope diagScope(timer,{phase},oscar_internal::{drain});"))
        applied.append(name)
    for pos, code in reversed(inserts):
        text = text[:pos] + code + text[pos:]
    return text, applied


def softmax_scopes(text):
    """Split the shared current Softmax source without moving its variables."""
    a,b=function(text,"Softmax")
    body=text[a:b]
    def before(anchor,code):
        nonlocal body
        if body.count(anchor)!=1:raise ValueError(f"Softmax phase anchor changed: {anchor}")
        body=body.replace(anchor,code+anchor)
    before("DataCopy(scores,work[scoreOffset+rowBase*kKvRows]",
           "oscar_internal::Scope diagLoad(timer,oscar_internal::SoftmaxLoad,oscar_internal::Vector);\n    ")
    before("const int32_t softmaxRows=",
           "diagLoad.Stop();oscar_internal::Scope diagMask(timer,oscar_internal::FiniteMask,oscar_internal::Vector);\n    ")
    before("const int32_t block=rowBase-lane*kLaneRows;","diagMask.Stop();\n    ")
    before("const SoftMaxShapeInfo shape{",
           "oscar_internal::Scope diagTiling(timer,oscar_internal::SoftmaxTiling);\n    ")
    before("SoftmaxFlashV2<float", "diagTiling.Stop();\n    ")
    before("auto alphaBlocks=naturalBuf.Get<float>();",
           "oscar_internal::Scope diagAlpha(timer,oscar_internal::AlphaUpdate,oscar_internal::Vector);\n    ")
    rounded="auto roundedP=naturalBuf.Get<bfloat16_t>();" if "auto roundedP=" in body else "auto rounded=naturalBuf.Get<bfloat16_t>();"
    before(rounded,"diagAlpha.Stop();oscar_internal::Scope diagPublish(timer,oscar_internal::SoftmaxPublish,oscar_internal::Store);\n    ")
    return text[:a]+body+text[b:]


def split_support_phases(text, filename):
    if filename == "merge_lse_bf16.cpp":
        replacements={
            "DataCopyPad(weights,partialLse_[row*splits_],lseCopy,lsePad);":
                "{oscar_internal::Scope diagLoad(timer,oscar_internal::MergeLoad,oscar_internal::Load);DataCopyPad(weights,partialLse_[row*splits_],lseCopy,lsePad);}",
            "// Bounded scan of LSE scalars":
                "oscar_internal::Scope diagWeights(timer,oscar_internal::MergeWeights,oscar_internal::Vector);\n      // Bounded scan of LSE scalars",
            "for (int32_t s=0; s<splits_; ++s) {\n        const float weight=":
                "diagWeights.Stop();oscar_internal::Scope diagReduce(timer,oscar_internal::MergeReduce,oscar_internal::Vector);\n      for (int32_t s=0; s<splits_; ++s) {\n        const float weight=",
            "DataCopy(values,partial_[(row*splits_+s)*dim_],dim_);":
                "{oscar_internal::Scope diagLoad(timer,oscar_internal::MergeLoad,oscar_internal::Load);DataCopy(values,partial_[(row*splits_+s)*dim_],dim_);}",
            "if (!Finite(scalar.GetValue(0))) rowStatus=2;":
                "if (!Finite(scalar.GetValue(0))) rowStatus=2;diagReduce.Stop();",
        }
        for anchor,replace in replacements.items():
            if text.count(anchor)!=1:raise ValueError(f"merge phase anchor changed: {anchor}")
            text=text.replace(anchor,replace)
    elif filename=="store_aligned_int2.cpp":
        text=re.sub(r"oscar_striped_store_simd_pack::PackCodes\([^;]*;",
            lambda m:"{oscar_internal::Scope diagPack(*diagnosticRecorder,oscar_internal::Pack,oscar_internal::Vector);"+m[0]+"}",text)
    elif filename=="attention_official_tasks.cpp":
        text=re.sub(r"DataCopy(?:Pad)?\((?:positionsGm|tasksGm)\[[^;]*;",
            lambda m:"{oscar_internal::Scope diagPublish(timer,oscar_internal::PreparePublish,oscar_internal::Store);"+m[0]+"}",text)
    return text


CV_SCOPES = {
    "Init": ("oscar_internal::InitPhase", "None"),
    "Process": ("oscar_internal::ProcessOther", "None"),
    "LoadTask": ("oscar_internal::TaskMetadata", "None"),
    "IsClusterMember": ("oscar_internal::TaskMetadata", "None"),
    "LoadQueries": ("oscar_internal::QueryLoad", "Store"),
    "LoadPacked": ("oscar_internal::HistoryLoad", "Load"),
    "LoadPackedInto": ("oscar_internal::HistoryLoad", "Load"),
    "LoadPrecise": ("oscar_internal::PreciseLoad", "Vector"),
    "Unpack": ("value?oscar_internal::UnpackV:oscar_internal::UnpackK", "Vector"),
    "PipelineUnpack": ("value?oscar_internal::UnpackV:oscar_internal::UnpackK", "Vector"),
    "PipelinePublishKv": ("oscar_internal::PublishKv", "Store"),
    "PipelineConsumePv": ("oscar_internal::MergeReduce", "Vector"),
    "PublishHistoryKv": ("oscar_internal::PublishKv", "Store"),
    "PublishKv": ("oscar_internal::PublishKv", "Store"),
    "LoadResidentB": ("oscar_internal::B1Load", "Load"),
    "Matmul": ("transposeB?oscar_internal::Qk:oscar_internal::Pv", "Fix"),
    "MatmulResidentB": ("transposeB?oscar_internal::Qk:oscar_internal::Pv", "Fix"),
    "MatmulAtomic": ("oscar_internal::Pv", "Fix"),
    "LoadQueriesBatched": ("oscar_internal::QueryLoad", "Store"),
    "Softmax": ("oscar_internal::SoftmaxMath", "Vector"),
    "RestoreState": ("oscar_internal::StateRestore", "Load"),
    "SpillState": ("oscar_internal::StateSpill", "Store"),
    "PublishNormalizedQueries": ("oscar_internal::Normalize", "Store"),
    "PublishRows": ("oscar_internal::OutputPublish", "Store"),
    "CubeTask": ("oscar_internal::TaskOther", "None"),
    "VectorTask": ("oscar_internal::TaskOther", "None"),
    "CubeHistory": ("oscar_internal::TaskOther", "None"),
    "VectorHistory": ("oscar_internal::TaskOther", "None"),
    "HistoryCubeTask": ("oscar_internal::TaskOther", "None"),
    "HistoryVectorTask": ("oscar_internal::TaskOther", "None"),
    "CubeCluster": ("oscar_internal::ClusterOther", "None"),
    "VectorCluster": ("oscar_internal::ClusterOther", "None"),
}


def kernel_clone(path, out):
    original = path.read_text()
    text = original
    cv = "attention_cv" in path.name
    # Resolve this source's simple symbol aliases before creating new symbols.
    for old, new in re.findall(r"^#define (\w+) (\w+)\s*$", text, re.M):
        if old.endswith(("_launch", "_kernel")):
            text = re.sub(r"^#define " + old + r" " + new + r"\s*\n", "", text, flags=re.M)
            text = re.sub(r"\b" + old + r"\b", new, text)
    symbols = sorted(set(re.findall(r"\b(?:oscar_)?[A-Za-z0-9_]+_(?:launch|kernel)\b", text)))
    symbols = [s for s in symbols if s.endswith("_kernel") or re.search(r"\bvoid\s+"+s+r"\s*\(",text)
               or ("OSCAR_STRIPED_LAUNCH("+s in text)]
    for symbol in symbols:
        text = re.sub(r"\b" + symbol + r"\b", symbol + "_diagnostic", text)
    # Each main kernel object owns its recorder. Store's nested quantizer
    # uses an explicit pointer to the parent's recorder, never another bank.
    classes = re.findall(r"class\s+(\w+)\s*\{", text)
    for cls in classes:
        if cls == "ClipQuantize":
            text = text.replace("class ClipQuantize {", "class ClipQuantize {\n public: oscar_internal::Recorder* diagnosticRecorder=nullptr;")
        else:
            text = text.replace("class " + cls + " {", "class " + cls + " {\n public: oscar_internal::Recorder timer;")
    text = text.replace('using namespace oscar_ascend_device;', '#include "'+str(HERE / "timer.h")+'"\nusing namespace oscar_ascend_device;', 1)
    if cv:
        text=softmax_scopes(text)
        text, applied = scope_functions(text, CV_SCOPES)
        for required in ("Init", "Process", "LoadTask", "Softmax", "Unpack"):
            if required not in applied:
                raise ValueError(f"{path.name}: missing phase anchor {required}")
    else:
        if "ClipQuantize" in classes:
            # Its Process/Merge scopes share AlignedStore's current invocation.
            a = text.index("class ClipQuantize {"); b = text.index("class AlignedStore {")
            child, applied_child = scope_functions(text[a:b], {"Process":("oscar_internal::Quantize","Vector"),"Merge":("oscar_internal::Quantize","Vector")})
            child = child.replace("diagScope(timer,", "diagScope(*diagnosticRecorder,")
            text = text[:a] + child + text[b:]
            text = text.replace("quant_.Init(&pipe_,dim);", "quant_.diagnosticRecorder=&timer;quant_.Init(&pipe_,dim);")
        phase = "PrepareMap" if "tasks" in path.name else "ProcessOther"
        scopes = {"Run":("oscar_internal::"+phase,"None"),"Process":("oscar_internal::ProcessOther","None"),
                  "Init":("oscar_internal::InitPhase","None"),"PublishOutput":("oscar_internal::OutputPublish","Store"),
                  "Publish":("oscar_internal::OutputPublish","Store"),"Read":("oscar_internal::MetadataRead","Load"),
                  "WriteRaw":("oscar_internal::RawStore","Store"),"WriteTag":("oscar_internal::TagCommit","Store")}
        # Do not instrument ClipQuantize twice.
        boundary=text.index("class AlignedStore {") if "ClipQuantize" in classes else 0
        tail, applied=scope_functions(text[boundary:],scopes);text=text[:boundary]+tail
        text=split_support_phases(text,path.name)
    # Narrow calls are nested, so their time is removed from containing phases.
    for pattern, phase, drain in ((r"CrossCoreWaitFlag\([^;]*\);","CrossWait","None"),
            (r"oscar_bf16::CastRne\([^;]*\);","Bf16Cast","Vector"),
            (r"SoftmaxFlashV2<[^;]*;","SoftmaxCompute","Vector")):
        text=re.sub(pattern,lambda m:"{oscar_internal::Scope diagInner(timer,oscar_internal::"+phase+",oscar_internal::"+drain+");"+m[0]+"}",text)
    # Extend only global entrypoints and their launch arguments. Per-object
    # Init/Run signatures and every arithmetic expression remain unchanged.
    globals_ = list(re.finditer(r'extern "C" __global__ __aicore__ void \w+\s*\(',text))
    for match in reversed(globals_):
        end=closing(text,match.end()-1);text=text[:end]+EXTRA+text[end:]
    # Macro-backed q4/q1 declaration has a common host launch signature.
    text=insert_calls(text,r"\bvoid\s+(?:\w+_launch_diagnostic|name)\s*\(",HOST_EXTRA)
    text=insert_calls(text,r"\b\w+<<<[^>]+>>>\s*\(",CALL_EXTRA)
    if cv:
        # Object declarations occur in both a macro and dimension branches.
        text=re.sub(r"(AttentionCv<[^;]+> op;)",lambda m:m[0]+"op.timer.Start(diagTicks,diagSelector,diagNode,true);",text)
        text=text.replace("op.Process()","op.Process();op.timer.Finish()")
    else:
        for cls in classes:
            if cls=="ClipQuantize":continue
            text=re.sub(r"("+cls+r"(?:<[^;]+>)? op;)",lambda m:m[0]+"op.timer.Start(diagTicks,diagSelector,diagNode,false);",text)
        # Append after each entrypoint's Run/Process, including if branches.
        text=insert_after_statement(text,r"\bop\.(?:Run|Process)\s*\(","op.timer.Finish();")
    # Resolve relative source headers without changing the source tree.
    def include(m):
        name=m[1]
        if name.startswith(("lib/","adv_api/")) or Path(name).is_absolute():return m[0]
        include_path=(path.parent/name).resolve()
        if not include_path.is_file():raise FileNotFoundError(include_path)
        return '#include "'+str(include_path)+'"'
    text=re.sub(r'^#include "([^"]+)"',include,text,flags=re.M)
    out.write_text("// independent diagnostic input SHA256 "+hashlib.sha256(original.encode()).hexdigest()+"\n"+text)
    return dict(source=str(path.relative_to(ROOT)),source_sha256=hashlib.sha256(original.encode()).hexdigest(),
                generated=str(out),phases=applied,symbols=symbols)


def insert_after_statement(text,pattern,code):
    for match in reversed(list(re.finditer(pattern,masked(text)))):
        end=closing(text,match.end()-1)+1
        while text[end].isspace():end+=1
        if text[end]!=";":raise ValueError("expected complete call statement")
        text=text[:end+1]+code+text[end+1:]
    return text


def binding_clone(source, names, out, declarations):
    text=source.read_text()
    # Keep audited common validation helpers, then only selected functions.
    first=min(function(text,name)[0] for name in names)
    if "AttentionStriped" in names or "AttentionStripedCluster" in names or "PrepareOfficial" in names:
        first=text.index("void PrepareOfficial(")
    else:
        first=min(function(text,name)[0] for name in names)
    prefix=text[:first]
    functions=[]
    for name in names:
        a,b=function(text,name);body=text[a:b]
        body=insert_calls(body,r"\bvoid\s+"+name+r"\s*\(",",at::Tensor diagTicks,at::Tensor diagSelector,int64_t diagNode")
        brace=body.index("{",closing(body,body.index("(",body.index("void "+name))))
        # Same owner as the first original tensor; no runtime host readback.
        owner=re.search(r"const at::Tensor&\s*(\w+)",body)[1]
        check='\n  TORCH_CHECK(diagTicks.device()=='+owner+'.device() && diagTicks.scalar_type()==at::kLong && diagTicks.is_contiguous() && diagTicks.numel()==96*(8+8*128),"invalid diagnostic bank");\n  TORCH_CHECK(diagSelector.device()=='+owner+'.device() && diagSelector.scalar_type()==at::kLong && diagSelector.is_contiguous() && diagSelector.numel()==8,"invalid diagnostic selector");\n  TORCH_CHECK(diagNode>0,"invalid diagnostic node");\n'
        body=body[:brace+1]+check+body[brace+1:]
        body=insert_calls(body,r"(?:\bLaunch|oscar_ascend::\w+_launch)\s*\(",",diagTicks.data_ptr(),diagSelector.data_ptr(),diagNode")
        body=re.sub(r"\b(\w+_launch)\b",r"\1_diagnostic",body)
        functions.append(body)
    schemas=[];implementations=[]
    for match in re.finditer(r'm\.impl\("([^"]+)"\s*,\s*&([^;]+)\);',text):
        op,impl=match.groups()
        if not any(re.match(name+r"(?:<|$)",impl) for name in names):continue
        if impl.startswith("AttentionStriped<") and "official_decode" not in op:continue
        if impl.startswith("AttentionStripedCluster<") and not any(x in op for x in ("perf_cluster","pipeline_cluster","resident_cluster")):continue
        start=text.index('m.def("'+op+'(');end=text.index(';',start)+1
        # Production prepare has optional positional arguments. Required
        # diagnostic operands must be keyword-only after those defaults.
        schema=text[start:end].replace(") -> ()",", *, Tensor(z!) diag_ticks, Tensor diag_selector, int diag_node) -> ()")
        schemas.append(schema);implementations.append('m.impl("'+op+'", &'+re.sub(r"\b(\w+_launch)\b",r"\1_diagnostic",impl)+');')
    if not schemas:raise ValueError(f"no schemas in {source}")
    # Header originals define workspace constants; declarations add distinct ABI.
    prefix=prefix.replace('namespace {','#include "diagnostic_launch.h"\nnamespace {',1)
    prefix=re.sub(r'#include "(include/[^"]+)"',lambda m:'#include "'+str(ROOT/'csrc'/m[1])+'"',prefix)
    out.write_text(prefix+"\n".join(functions)+'\n}\nTORCH_LIBRARY_FRAGMENT(oscar_internal_ops,m){\n'+"\n".join(schemas)+'\n}\nTORCH_LIBRARY_IMPL(oscar_internal_ops,PrivateUse1,m){\n'+"\n".join(implementations)+'\n}\n')
    return [re.search(r'm.def\("([^\(]+)',s)[1] for s in schemas]


def generate(directory):
    directory=Path(directory).resolve()
    if directory.is_relative_to(ROOT/'csrc') or directory.is_relative_to(ROOT/'references'):
        raise ValueError("diagnostics must be generated outside source/reference trees")
    directory.mkdir(parents=True,exist_ok=True)
    sources=["attention_cv_official_perf_cluster4.cpp","attention_cv_official_perf_cluster16.cpp",
             "attention_cv_official_decode.cpp","attention_official_tasks.cpp","store_aligned_int2.cpp","merge_lse_bf16.cpp",
             "attention_cv_official_pipeline_cluster4.cpp","attention_cv_official_resident_cluster4.cpp",
             "attention_cv_official_pipeline_cluster16.cpp"]
    records=[kernel_clone(ROOT/'csrc/kernels'/name,directory/name) for name in sources]
    headers=["oscar_official_decode_launch.h","oscar_official_perf_cluster_launch.h","oscar_official_tasks_launch.h","oscar_aligned_store_launch.h","oscar_merge_bf16_launch.h","oscar_official_pipeline_cluster_launch.h"]
    decl=[]
    for name in headers:
        text=(ROOT/'csrc/include'/name).read_text()
        # Expand simple declaration macro before extracting declarations.
        macro=re.search(r'#define (\w+)\(name\) \\\n(.*?)(?=\n\w+\()',text,re.S)
        if macro:
            body=macro[2].replace("\\\n","")
            text=text[:macro.start()]+text[macro.end():]
            text=re.sub(macro[1]+r"\((\w+)\)",lambda m:re.sub(r"\bname\b",m[1],body),text)
        for m in re.finditer(r"void\s+(\w+_launch)\s*\(",text):
            end=closing(text,m.end()-1)
            decl.append(text[m.start():end].replace(m[1],m[1]+"_diagnostic")+HOST_EXTRA+");")
    (directory/'diagnostic_launch.h').write_text('#pragma once\n#include <cstdint>\nnamespace oscar_ascend {\n'+'\n'.join(decl)+'\n}\n')
    specifications=[("official_attention_bindings.cpp",["AttentionStriped","PrepareOfficial"]),
       ("official_perf_attention_bindings.cpp",["AttentionStripedCluster"]),
       ("aligned_store_bindings.cpp",["StoreAligned","CopyQuery"]),
       ("merge_bf16_bindings.cpp",["MergeBf16"]),
       ("official_pipeline_attention_bindings.cpp",["AttentionStripedCluster"])]
    ops=[];bindings=[]
    for name,names in specifications:
        dst=directory/name;ops+=binding_clone(ROOT/'csrc'/name,names,dst,decl);bindings.append(str(dst))
    op_sources={}
    for op in ops:
        if "prepare" in op:source="attention_official_tasks.cpp"
        elif "store_aligned" in op or "copy_validate_bf16_query" in op:source="store_aligned_int2.cpp"
        elif "merge" in op:source="merge_lse_bf16.cpp"
        elif "pipeline_cluster16" in op:source="attention_cv_official_pipeline_cluster16.cpp"
        elif "pipeline_cluster4" in op:source="attention_cv_official_pipeline_cluster4.cpp"
        elif "resident_cluster4" in op:source="attention_cv_official_resident_cluster4.cpp"
        elif "perf_cluster16" in op:source="attention_cv_official_perf_cluster16.cpp"
        elif "perf_cluster4" in op:source="attention_cv_official_perf_cluster4.cpp"
        elif "decode" in op:source="attention_cv_official_decode.cpp"
        else:raise ValueError(f"operator source mapping missing: {op}")
        op_sources[op]=next(r for r in records if Path(r['source']).name==source)
    manifest=dict(schema_id="oscar_internal_cycles_v1",sources=records,operators=ops,operator_sources=op_sources,bindings=bindings,
                  header=str(directory/'diagnostic_launch.h'),kernels=[r['generated'] for r in records],
                  unavailable=["native library internal phases, including BF16 rotation/final-inverse matmul",
                               "copy_validate_current whole-kernel boundary only"])
    (directory/'generation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (directory/'sources.cmake').write_text('set(DIAG_KERNELS '+' '.join(manifest['kernels'])+')\nset(DIAG_BINDINGS '+' '.join(bindings)+')\n')
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--output-dir",required=True)
    print(json.dumps(generate(parser.parse_args().output_dir)))
