"""Read-only saved-replay verification in the real bundled Chromium browser."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'temp/replay_browser_tools'))
if (ROOT/'temp/replay_browsers').is_dir():
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH',str(ROOT/'temp/replay_browsers'))
from . import replay_layout as view
from . import replay


def audit(folder, out):
    from playwright.sync_api import sync_playwright
    out=Path(out).resolve()
    values, _ = replay.records(folder)
    reference = view.original_style(view.parse_page(ROOT / 'assets/replay_reference/replay (1).html')[0])
    checks, errors = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=['--no-sandbox'])
        page = browser.new_page(viewport={'width': 1720, 'height': 1150}, device_scale_factor=1)
        page.on('pageerror', lambda error: errors.append(str(error)))
        for index, scene in enumerate(values):
            name = 'index.html' if index == 0 else scene + '.html'
            assert view.original_style((out / name).read_text()).startswith(reference)
            page.goto((out / name).as_uri())
            assert page.locator('#truth').get_attribute('width') == '800'
            assert page.locator('#belief').get_attribute('height') == '600'
            assert not page.locator('#candidate-layer').is_checked()
            assert page.locator('#points-layer').is_checked() and page.locator('#graph-layer').is_checked()
            arms = page.locator('#arm option').evaluate_all('(xs)=>xs.map(x=>x.value)')
            assert set(arms) == set(values[scene])
            for arm in arms:
                page.select_option('#arm', arm)
                record = values[scene][arm]
                result = page.evaluate('''()=>{
                  const input=document.getElementById('timeline'), n=Number(input.max);
                  let frames=0,events=0,previews=0,worlds=0,assumptionLeafFrames=0;
                  const set=i=>{input.value=i;input.dispatchEvent(new Event('input',{bubbles:true}));};
                  const worldCheck=()=>{
                    if(!window.replayState.worldCount)return;
                    const select=document.getElementById('world'),byID={};
                    for(const option of [...select.options]){
                      select.value=option.value;select.dispatchEvent(new Event('change',{bubbles:true}));
                      const s=window.replayState;
                      if(s.worldKind!=='conditional_world'||s.leafCount>64)throw Error('world kind/leaf budget');
                      (byID[s.worldID]??={})[s.worldView]=s.worldGrid;
                    }
                    for(const w of Object.values(byID)){
                      if(!w.mean||!w.risk)throw Error('missing world mean/risk');
                      if(w.mean.some((v,i)=>v===null||w.risk[i]===null||w.risk[i]<v-1e-8))throw Error('world envelope below mean');
                    }
                  };
                  for(let i=0;i<=n;i++){
                    set(i);const s=window.replayState;frames++;
                    if(s.visiblePointTimes.some(t=>t>s.t+1e-8))throw Error('future measurement');
                    if(s.snapshotTime!==null&&s.snapshotTime>s.t+1e-8)throw Error('future graph');
                    if(s.worldTime!==null&&s.worldTime>s.t+1e-8)throw Error('future world');
                    if(s.worldCount){worlds++;assumptionLeafFrames+=s.assumptionLeafCount;}
                  }
                  const terminal={t:window.replayState.t,sinr:window.replayState.actualSINR,stats:document.getElementById('stats').textContent};
                  for(const mark of [...document.querySelectorAll('#event-markers button')]){
                    mark.click();events++;worldCheck();
                    const select=document.getElementById('decision-route');
                    for(const option of [...select.options].filter(x=>x.value!=='')){
                      select.value=option.value;select.dispatchEvent(new Event('change',{bubbles:true}));
                      if(window.replayState.previewId===null)throw Error('missing route preview');previews++;
                    }
                  }
                  set(0);
                  if(window.replayState.visiblePointTimes.some(t=>t>1e-8)||window.replayState.worldCount)throw Error('rewind leaks');
                  return {frames,events,previews,worlds,assumptionLeafFrames,terminal};
                }''')
                assert result['frames'] == len(record['frames'])
                assert result['events'] == sum(w['event'] for w in record['warnings'])
                assert abs(result['terminal']['t'] - record['metrics']['T']) < 1e-8
                assert abs(result['terminal']['sinr'] - record['frames'][-1]['actual_SINR_db']) < 1e-8
                if record['metrics']['regression_only']:
                    assert '仅回归，不启失联' in result['terminal']['stats']
                else:
                    assert 'SINR<' in result['terminal']['stats']
                if record['metrics']['link_lost']:
                    assert result['terminal']['sinr'] < record['link']['minimum_sinr_db'] and 'SINR失联' in result['terminal']['stats']
                checks.append(dict(scene=scene, arm=arm, **result))
                page.select_option('#layer', 'std')
                page.select_option('#layer', 'mean')
                if index == 0 and arm in ('numeric_gp', 'numeric_world', 'llm','structured','base_4b','rl_4b'):
                    # Clear preview, then show a real warning/world snapshot.
                    if page.locator('#event-markers button').count():
                        page.locator('#event-markers button').first.click()
                    page.evaluate("()=>{const x=document.getElementById('decision-route');x.value='';x.dispatchEvent(new Event('change',{bubbles:true}));}")
                    if page.evaluate('window.replayState.worldCount'):
                        page.select_option('#world', page.locator('#world option').first.get_attribute('value'))
                    page.screenshot(path=str(out / (arm + '.png')), full_page=True)
            page.select_option('#arm', arms[0])
            page.click('#play')
            page.wait_for_timeout(300)
            page.click('#play')
        browser.close()
    assert not errors, errors
    result = dict(status='passed', real_browser=True, checks=checks, page_errors=errors,
        arms=len(checks), frames=sum(x['frames'] for x in checks),
        warnings=sum(x['events'] for x in checks), previews=sum(x['previews'] for x in checks),
        quadtree_frames=sum(x['worlds'] for x in checks),
        original_CSS_and_800x600=True, risk_envelope_at_least_mean=True,
        SINR_terminal_and_regression_labels=True, model_calls=0, truth_queries=0)
    (out / 'browser_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'checks'}, ensure_ascii=False))


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('out');a=p.parse_args();audit(a.folder,a.out)
