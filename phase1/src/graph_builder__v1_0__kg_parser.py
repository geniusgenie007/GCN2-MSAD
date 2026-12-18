import os
import json
import xml.etree.ElementTree as ET
import networkx as nx

def parse_cve(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    triples = []
    for item in data.get('CVE_Items', []):
        cve_id = item['cve']['CVE_data_meta']['ID']
        weaknesses = item.get('cve', {}).get('problemtype', {}).get('problemtype_data', [])
        for entry in weaknesses:
            for desc in entry.get('description', []):
                cwe_id = desc.get('value')
                if cwe_id and cwe_id != 'NVD-CWE-Other' and cwe_id != 'NVD-CWE-noinfo':
                    triples.append((cve_id, 'has_weakness', cwe_id))
    return triples

def parse_cwe(filepath):
    tree = ET.parse(filepath)
    root = tree.getroot()
    ns = {'ns': 'http://cwe.mitre.org/cwe-6'}

    triples = []
    for weakness in root.findall('.//ns:Weakness', ns):
        cwe_id = weakness.get('ID')
        related_nodes = weakness.findall('.//ns:Related_Weaknesses/ns:Related_Weakness', ns)
        for rel in related_nodes:
            target_id = rel.get('CWE_ID')
            if cwe_id and target_id:
                triples.append((f'CWE-{cwe_id}', 'related_to', f'CWE-{target_id}'))
    return triples

def parse_capec(filepath):
    tree = ET.parse(filepath)
    root = tree.getroot()

    triples = []
    for attack in root.findall('.//AttackPattern'):
        capec_id = attack.get('ID')
        related_weaknesses = attack.find('Related_Weaknesses')
        if related_weaknesses:
            for rw in related_weaknesses.findall('Related_Weakness'):
                cwe_id = rw.get('CWE_ID') or rw.get('ID')
                if capec_id and cwe_id:
                    if not str(cwe_id).startswith("CWE-"):
                        cwe_id = f"CWE-{cwe_id}"
                    triples.append((f'CAPEC-{capec_id}', 'targets', cwe_id))
    return triples

def build_kg_from_all():
    base_path = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_path, '..', 'data', 'kg_raw')

    # File paths
    cve_path = os.path.join(data_path, 'nvdcve-1.1-2023.json')
    cwe_path = os.path.join(data_path, 'cwec_v4.12.xml')
    capec_path = os.path.join(data_path, 'capec_sample.xml')  

    # Parse all sources
    cve_triples = parse_cve(cve_path)
    cwe_triples = parse_cwe(cwe_path)
    capec_triples = parse_capec(capec_path)

    all_triples = cve_triples + cwe_triples + capec_triples

    # Build graph
    G = nx.DiGraph()
    for h, r, t in all_triples:
        G.add_edge(h, t, relation=r)

    print(f"[INFO] Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    return G, all_triples

if __name__ == "__main__":
    G, triples = build_kg_from_all()
    # Export triples for inspection
    with open("triples.csv", "w", encoding="utf-8") as f:
        f.write("Head,Relation,Tail\n")
        for h, r, t in triples:
            f.write(f"{h},{r},{t}\n")