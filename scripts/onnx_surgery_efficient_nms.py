from pathlib import Path
import onnx 
import onnx_graphsurgeon as gs 
import numpy as np 

ONNX_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "onnx_files"
graph = gs.import_onnx(onnx.load(str(ONNX_DIR / "yolov8n_step2_coords.onnx")))
final_boxes, scores_slice_out = graph.outputs[0],graph.outputs[1]

num_detections    = gs.Variable(name="num_detections",    dtype=np.int32)
detection_boxes   = gs.Variable(name="detection_boxes",   dtype=np.float32)
detection_scores  = gs.Variable(name="detection_scores",  dtype=np.float32)
detection_classes = gs.Variable(name="detection_classes", dtype=np.int32)

nms_attrs = {
    'plugin_version': '1',
    'score_threshold': 0.1,
    "iou_threshold": 0.45,
    "max_output_boxes": 300,
    "background_class": -1,
    "score_activation": 0,
    "box_coding": 0
}

nms_node = gs.Node(
    op = 'EfficientNMS_TRT',
    name = 'efficient_nms_trt_plugin',
    attrs=nms_attrs,
    inputs=[final_boxes,scores_slice_out],
    outputs=[num_detections,detection_boxes,detection_scores,detection_classes]
)

graph.nodes.append(nms_node)
graph.outputs = [num_detections,detection_boxes,detection_scores,detection_classes]
graph.cleanup().toposort()
onnx.save(gs.export_onnx(graph), str(ONNX_DIR / "yolov8n_efficient_nms_t010.onnx"))
print("[+] Saved yolov8n_efficient_nms_t010.onnx (score_threshold=0.1)")