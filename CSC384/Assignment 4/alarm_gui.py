#!/usr/bin/env python3
"""
ALARM Network — Web GUI Server

A lightweight HTTP server for visualizing Bayesian network
inference on the ALARM ICU monitoring network (CSC384 Assignment 4).

Usage:
    python3 alarm_gui.py [-p PORT]
"""

import sys
import os
import getopt
import json
import time
import webbrowser
from http.server import HTTPServer, BaseHTTPRequestHandler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from bnetbase import Variable, Factor, BN, normalize, min_fill_ordering
from bnetbase import multiply_factors, restrict_factor, sum_out_variable, VE

from alarm import alarm_network

# ── Network metadata ─────────────────────────────────────────────

ROOT_VARS = {
    'HYPOVOLEMIA', 'LVFAILURE', 'ERRLOWOUTPUT', 'ERRCAUTER',
    'INSUFFANESTH', 'ANAPHYLAXIS', 'KINKEDTUBE', 'FIO2',
    'PULMEMBOLUS', 'INTUBATION', 'DISCONNECT', 'MINVOLSET',
}

OBSERVABLE_VARS = {
    'HISTORY', 'CVP', 'PCWP', 'HRBP', 'HREKG', 'HRSAT',
    'EXPCO2', 'MINVOL', 'SAO2', 'PAP', 'PRESS',
    'BP',
}

VARIABLE_LABELS = {
    'HYPOVOLEMIA': 'Hypovolemia', 'LVFAILURE': 'LV Failure',
    'ERRLOWOUTPUT': 'Err Low Output', 'ERRCAUTER': 'Err Cautery',
    'INSUFFANESTH': 'Insuff Anesth', 'ANAPHYLAXIS': 'Anaphylaxis',
    'KINKEDTUBE': 'Kinked Tube', 'FIO2': 'FiO2',
    'PULMEMBOLUS': 'Pulm Embolus', 'INTUBATION': 'Intubation',
    'DISCONNECT': 'Disconnect', 'MINVOLSET': 'MinVol Set',
    'LVEDVOLUME': 'LVED Volume', 'STROKEVOLUME': 'Stroke Vol',
    'TPR': 'TPR', 'SHUNT': 'Shunt', 'VENTMACH': 'Vent Mach',
    'VENTTUBE': 'Vent Tube', 'VENTLUNG': 'Vent Lung',
    'VENTALV': 'Vent Alv', 'ARTCO2': 'Art CO2',
    'CATECHOL': 'Catechol', 'HR': 'HR', 'CO': 'CO',
    'PVSAT': 'PvSat', 'BP': 'BP',
    'HISTORY': 'History', 'CVP': 'CVP', 'PCWP': 'PCWP',
    'HRBP': 'HR(BP)', 'HREKG': 'HR(EKG)', 'HRSAT': 'HR(Sat)',
    'EXPCO2': 'ExpCO2', 'MINVOL': 'MinVol', 'SAO2': 'SaO2',
    'PAP': 'PAP', 'PRESS': 'Press',
}

SCENARIOS = [
    {
        "name": "Prior (no evidence)",
        "query": "ANAPHYLAXIS",
        "evidence": {},
    },
    {
        "name": "Low blood pressure",
        "query": "ANAPHYLAXIS",
        "evidence": {"BP": "LOW"},
    },
    {
        "name": "Shock signs",
        "query": "HYPOVOLEMIA",
        "evidence": {"BP": "LOW", "HR": "HIGH"},
    },
    {
        "name": "Heart failure workup",
        "query": "LVFAILURE",
        "evidence": {"CVP": "HIGH", "PCWP": "HIGH"},
    },
    {
        "name": "Ventilator alarm",
        "query": "DISCONNECT",
        "evidence": {"PRESS": "ZERO", "MINVOL": "ZERO"},
    },
    {
        "name": "Low oxygen",
        "query": "PULMEMBOLUS",
        "evidence": {"SAO2": "LOW", "EXPCO2": "LOW"},
    },
    {
        "name": "Sensor error",
        "query": "ERRCAUTER",
        "evidence": {"HREKG": "LOW", "HRSAT": "NORMAL"},
    },
]


def _build_var_map():
    """Build name→Variable lookup from the ALARM network."""
    return {v.name: v for v in alarm_network.variables()}


def _extract_edges():
    """Extract parent→child edges from factor scopes.
    Convention: Factor scope = [child, parent1, parent2, ...].
    Root priors have scope = [child] only (no edges)."""
    edges = []
    for f in alarm_network.factors():
        scope = f.get_scope()
        if len(scope) > 1:
            child = scope[0]
            for parent in scope[1:]:
                edges.append({"source": parent.name, "target": child.name})
    return edges


def _get_network_info():
    """Return full network structure for the GUI."""
    var_map = _build_var_map()
    variables = []
    for v in alarm_network.variables():
        cat = "root" if v.name in ROOT_VARS else (
              "observable" if v.name in OBSERVABLE_VARS else "intermediate")
        variables.append({
            "name": v.name,
            "label": VARIABLE_LABELS.get(v.name, v.name),
            "domain": v.domain(),
            "category": cat,
        })
    return {
        "variables": variables,
        "edges": _extract_edges(),
        "scenarios": SCENARIOS,
    }


def _run_query(query_name, evidence_dict):
    """Run VE and return posterior distribution."""
    var_map = _build_var_map()

    query_var = var_map.get(query_name)
    if query_var is None:
        return {"error": f"Unknown variable: {query_name}"}

    # Set evidence
    ev_vars = []
    for vname, vval in evidence_dict.items():
        v = var_map.get(vname)
        if v is None:
            return {"error": f"Unknown evidence variable: {vname}"}
        if vval not in v.domain():
            return {"error": f"Invalid value '{vval}' for {vname}"}
        if vname == query_name:
            return {"error": f"Cannot set evidence on query variable {vname}"}
        v.set_evidence(vval)
        ev_vars.append(v)

    start = time.time()
    try:
        probs = VE(alarm_network, query_var, ev_vars)
    except Exception as e:
        return {"error": f"VE failed: {e}"}
    elapsed = time.time() - start

    result = []
    for i, val in enumerate(query_var.domain()):
        result.append({"value": val, "prob": round(probs[i], 6)})

    return {"result": result, "time": round(elapsed, 4)}


def _run_diagnose_all(evidence_dict):
    """Run VE for every root cause variable and return ranked results."""
    var_map = _build_var_map()

    # Set evidence
    ev_vars = []
    for vname, vval in evidence_dict.items():
        v = var_map.get(vname)
        if v is None:
            return {"error": f"Unknown evidence variable: {vname}"}
        if vval not in v.domain():
            return {"error": f"Invalid value '{vval}' for {vname}"}
        v.set_evidence(vval)
        ev_vars.append(v)

    start = time.time()
    diagnoses = []
    for rname in sorted(ROOT_VARS):
        rv = var_map[rname]
        if rname in evidence_dict:
            continue  # skip if it's evidence
        try:
            probs = VE(alarm_network, rv, ev_vars)
        except Exception as e:
            continue
        # For binary TRUE/FALSE vars, report P(TRUE). For others, report max.
        domain = rv.domain()
        if 'TRUE' in domain:
            idx = domain.index('TRUE')
            diagnoses.append({
                "name": rname,
                "label": VARIABLE_LABELS.get(rname, rname),
                "prob": round(probs[idx], 6),
                "value": "TRUE",
                "domain": domain,
                "probs": [round(p, 6) for p in probs],
                "binary": True,
            })
        else:
            # Multi-valued: report full distribution
            max_idx = probs.index(max(probs))
            diagnoses.append({
                "name": rname,
                "label": VARIABLE_LABELS.get(rname, rname),
                "prob": round(probs[max_idx], 6),
                "value": domain[max_idx],
                "domain": domain,
                "probs": [round(p, 6) for p in probs],
                "binary": False,
            })

    elapsed = time.time() - start

    # Sort by probability descending
    diagnoses.sort(key=lambda d: d["prob"], reverse=True)

    return {"diagnoses": diagnoses, "time": round(elapsed, 4)}


# ── HTTP handler ─────────────────────────────────────────────────

class AlarmHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        sys.stderr.write(f"[alarm] {args[0]}\n")

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, path):
        try:
            with open(path, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_error(404, "File not found")

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length))

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self._send_html(os.path.join(SCRIPT_DIR, "alarm_gui.html"))
        elif self.path == "/api/network":
            self._send_json(_get_network_info())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/api/query":
            body = self._read_body()
            query = body.get("query", "")
            evidence = body.get("evidence", {})
            result = _run_query(query, evidence)
            self._send_json(result)
        elif self.path == "/api/diagnose_all":
            body = self._read_body()
            evidence = body.get("evidence", {})
            result = _run_diagnose_all(evidence)
            self._send_json(result)
        else:
            self.send_error(404)


def main(argv):
    port = 8386

    try:
        opts, _ = getopt.getopt(argv, "hp:", ["port="])
    except getopt.GetoptError:
        print("Usage: python3 alarm_gui.py [-p PORT]")
        sys.exit(2)

    for opt, arg in opts:
        if opt == "-h":
            print(__doc__)
            sys.exit()
        elif opt in ("-p", "--port"):
            port = int(arg)

    host = "0.0.0.0"
    server = HTTPServer((host, port), AlarmHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"ALARM Network GUI running at {url}")
    print("Using inference routines from bnetbase.py")
    print("Press Ctrl+C to stop.\n")

    try:
        webbrowser.open(url)
    except Exception:
        pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main(sys.argv[1:])
