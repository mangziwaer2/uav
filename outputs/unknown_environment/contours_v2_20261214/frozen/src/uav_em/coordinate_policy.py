"""Factorized token grammar for generated coordinates, without a point menu.

One metre quantization over the entire map; zero, one or two generated points.
Geometry/support/route feasibility remains the real tool's responsibility.
"""
import json
from .action_interface import prepare as finite_prepare,display_numbers,node_actions
from .io import wire


def prepare(messages,seed):
    payload=json.loads(messages[-1]['content']);public=payload['public']
    id_sets=list(dict.fromkeys(tuple(a['node_ids']) for a in node_actions(public)))
    # IDs stay selectable independently of freely generated map coordinates.
    prefixes=[wire(dict(node_ids=list(ids))).decode()[:-1]+',"new_xy":' for ids in id_sets]
    domain=dict(kind='factorized_coordinates_v1',prefixes=prefixes,
                x_values=list(range(121)),y_values=list(range(101)),maximum_points=2)
    public=display_numbers(public)
    public['coordinate_domain']=dict(resolution_m=1,bounds_m=[[0,120],[0,100]],maximum_new_points=2,
        node_ID_sets=[list(ids) for ids in id_sets],
        semantics='generate coordinates, not a finite list of offered points; each is independently tool-validated')
    return [dict(role='system',content='你为UAV提出节点。只用公开因果信息，未知不等于安全。选择一个node_ID_sets，并自由生成0至2个整米XY坐标；范围x=0..120,y=0..100。公共通道须覆盖。避免建筑、共同GP计价窗unknown和超原余程；逐点校验，不能捏造未来读数。只返回{"node_ids":[...],"new_xy":[[x,y],...]}。'),
        dict(role='user',content=wire(dict(public=public,feedback=payload.get('feedback'))).decode())],domain


class ProductGrammar:
    """A small acyclic NFA of token tries; avoids Cartesian enumeration."""
    def __init__(self,tokenizer,domain):
        self.eos=tokenizer.eos_token_id;self.nodes=[{}];self.epsilon={};self.cache={():frozenset({0})}
        def new():self.nodes.append({});return len(self.nodes)-1
        def segment(start,values):
            end=new()
            for value in values:
                at=start
                for token in tokenizer.encode(value,add_special_tokens=False):
                    targets=self.nodes[at].get(token)
                    if targets is None:
                        nxt=new();self.nodes[at][token]={nxt}
                    else:nxt=next(iter(targets))
                    at=nxt
                self.epsilon.setdefault(at,set()).add(end)
            return end
        for count in (0,1,2):
            at=new();self.epsilon.setdefault(0,set()).add(at)
            at=segment(at,domain['prefixes']);at=segment(at,['['])
            for i in range(count):
                at=segment(at,[('' if i==0 else ',')+'['])
                at=segment(at,[str(x) for x in domain['x_values']]);at=segment(at,[','])
                at=segment(at,[str(y) for y in domain['y_values']]);at=segment(at,[']'])
            at=segment(at,[']}']);end=new();self.nodes[at][self.eos]={end}
            self.nodes[end][self.eos]={end}

    def closure(self,states):
        found=set(states);todo=list(states)
        while todo:
            for s in self.epsilon.get(todo.pop(),()):
                if s not in found:found.add(s);todo.append(s)
        return frozenset(found)

    def states(self,prefix):
        prefix=tuple(prefix)
        if prefix in self.cache:return self.closure(self.cache[prefix])
        previous=self.states(prefix[:-1]);token=prefix[-1]
        result=self.closure({t for s in previous for t in self.nodes[s].get(token,())})
        if not result:raise ValueError('decoder left factorized coordinate grammar')
        self.cache[prefix]=result
        return result

    def allowed(self,prefix):
        return sorted({token for s in self.states(prefix) for token in self.nodes[s]})
