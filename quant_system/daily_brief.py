"""Compact daily briefing shared by real and paper account reports.

The brief is intentionally limited to:
1. account overview (assets / daily P&L / period P&L / position)
2. holdings: each position's daily move and P&L
3. A-share market move today and US market move overnight
4. a few short, data-driven suggestions
No ETF watchlist and no technical scores are rendered.
"""
import html
import math


def number(value):
    if isinstance(value, bool):
        return None
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def fmt(value, suffix='', signed=False):
    value = number(value)
    return '—' if value is None else (f'{value:+.1f}' if signed else f'{value:,.1f}') + suffix


def money(value, signed=False, suffix='元'):
    value = number(value)
    if value is None:
        return '—'
    return (f'{value:+,.2f}' if signed else f'{value:,.2f}') + suffix


def pct(value, signed=True):
    value = number(value)
    if value is None:
        return '—'
    return f'{value:+.2f}%' if signed else f'{value:.2f}%'


def price_text(value, code=''):
    value = number(value)
    if value is None:
        return '—'
    code = str(code or '')
    if code.startswith(('6', '0', '3')):
        return f'{value:,.2f}'
    return f'{value:,.3f}' if abs(value) < 1000 else f'{value:,.2f}'


def shares_text(value):
    value = number(value)
    if value is None:
        return '—'
    return str(int(value)) if float(value).is_integer() else f'{value:g}'


def display_day(day):
    day = str(day or '').replace('-', '')
    if len(day) == 8 and day.isdigit():
        return f'{day[:4]}.{day[4:6]}.{day[6:8]}'
    return day


def tone(value):
    value = number(value)
    if value is None:
        return 'flat'
    return 'up' if value > 0 else 'down' if value < 0 else 'flat'


def account_total(report):
    """Kept for backward compatibility with older callers/tests."""
    p = report.get('portfolio') or {}
    if report.get('type') == 'paper':
        label, value = '模拟盘总盈亏', p.get('total_pnl_all')
    elif number(p.get('lifetime_pnl')) is not None:
        label, value = '累计总盈亏（2024年入市至今）', p['lifetime_pnl']
    else:
        label, value = '今年总盈亏', p.get('total_pnl_all')
    return label, '—' if number(value) is None else f'{value:+,.2f}元'


def market_snapshot(indices, day):
    """Keep only date-verified closing changes; never label cached prices as today."""
    result = []
    for code in ('000001', '399001', '399006', '000300'):
        info = indices.get(code, {})
        bars = info.get('data', [])
        bars = sorted((b for b in bars if str(b.get('date', '')).replace('-', '') <= day),
                      key=lambda b: str(b.get('date', '')).replace('-', ''))
        if len(bars) < 2:
            continue
        last, prev = bars[-1], bars[-2]
        close, previous = number(last.get('close')), number(prev.get('close'))
        if close is None or previous is None or previous <= 0:
            continue
        result.append({'code': code, 'name': info.get('name', code),
                       'date': str(last.get('date', '')).replace('-', ''),
                       'change_pct': (close / previous - 1) * 100})
    return result


def account_overview(report):
    p = report.get('portfolio') or {}
    account = report.get('account') or {}
    total_assets = number(p.get('total_assets'))
    total_value = number(p.get('total_value'))
    cash_ratio = number(p.get('cash_ratio'))
    position_pct = None
    if cash_ratio is not None:
        position_pct = 100 - cash_ratio
    elif total_assets and total_value is not None:
        position_pct = total_value / total_assets * 100
    return {
        'paper': report.get('type') == 'paper',
        'total_assets': total_assets,
        'total_value': total_value,
        'cost': number(p.get('total_cost')),
        'cash': number(p.get('available_cash')),
        'position_pct': position_pct,
        'daily_pnl': number(p.get('total_daily_pnl')),
        'total_pnl_all': number(p.get('total_pnl_all')),
        'total_pnl_all_pct': number(p.get('total_pnl_all_pct')),
        'total_pnl': number(p.get('total_pnl')),
        'total_pnl_pct': number(p.get('total_pnl_pct')),
        'dividend_receivable': number(p.get('dividend_receivable')),
        'lifetime_pnl': number(p.get('lifetime_pnl')),
        'initial_capital': number(account.get('initial_capital')),
    }


def holdings_rows(report):
    p = report.get('portfolio') or {}
    raw = p.get('holdings')
    if raw is None:
        raw = (report.get('long_term') or {}).get('holdings') or []
    stale = {str(c) for c in (report.get('stale_codes') or [])}
    rows = []
    for h in raw:
        if not isinstance(h, dict):
            continue
        code = str(h.get('code', ''))
        shares = number(h.get('shares'))
        price = number(h.get('price'))
        cost = number(h.get('cost'))
        prev_close = number(h.get('prev_close'))
        value = number(h.get('value'))
        if value is None and price is not None and shares is not None:
            value = price * shares
        daily_pct = number(h.get('daily_pnl_pct'))
        if daily_pct is None and price is not None and prev_close:
            daily_pct = (price / prev_close - 1) * 100
        daily_pnl = number(h.get('daily_pnl'))
        if daily_pnl is None and price is not None and prev_close is not None and shares is not None:
            daily_pnl = (price - prev_close) * shares
        pnl = number(h.get('pnl'))
        if pnl is None and value is not None and cost is not None and shares is not None:
            pnl = value - cost * shares
        pnl_pct = number(h.get('pnl_pct'))
        if pnl_pct is None and pnl is not None and cost and shares:
            pnl_pct = pnl / (cost * shares) * 100
        weight = number(h.get('weight'))
        if weight is None and value is not None and number(p.get('total_assets')):
            weight = value / number(p.get('total_assets')) * 100
        rows.append({
            'code': code,
            'name': str(h.get('name') or code),
            'shares': shares,
            'cost': cost,
            'price': price,
            'value': value,
            'daily_pct': daily_pct,
            'daily_pnl': daily_pnl,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'weight': weight,
            'is_stale': code in stale,
        })
    rows.sort(key=lambda r: (-(r['value'] if r['value'] is not None else -1), r['code']))
    return rows


def a_share_indices(report):
    today = str(report.get('date') or '').replace('-', '')
    by_code = {}
    for item in report.get('market_snapshot') or []:
        if isinstance(item, dict):
            by_code[str(item.get('code'))] = item
    order = [('000001', '上证指数'), ('399001', '深证成指'),
             ('399006', '创业板指'), ('000300', '沪深300')]
    rows = []
    for code, fallback_name in order:
        item = by_code.get(code)
        if not item:
            continue
        date = str(item.get('date') or '').replace('-', '')
        current = bool(date) and date == today
        rows.append({
            'code': code,
            'name': item.get('name') or fallback_name,
            'date': date,
            'current': current,
            'change_pct': number(item.get('change_pct')) if current else None,
        })
    return rows


def market_signals(report):
    timing = report.get('timing') or {}
    sentiment = timing.get('sentiment') or {}
    sig = sentiment.get('signals') or {}
    return {
        'volume_yi': number(sig.get('成交额(亿)')),
        'ratio': number(sig.get('涨跌比')),
        'limit_up': number(sig.get('涨停家数')),
        'limit_down': number(sig.get('跌停家数')),
        'level': sentiment.get('level'),
        'estimated': bool(sentiment.get('estimated')),
        'regime': None if timing.get('data_insufficient') else timing.get('regime_name'),
        'insufficient': bool(timing.get('data_insufficient')),
    }


def a_share_comment(report):
    rows = a_share_indices(report)
    current = [r for r in rows if r['current'] and r['change_pct'] is not None]
    sig = market_signals(report)
    if not current:
        return 'A股指数数据待更新。'
    changes = [r['change_pct'] for r in current]
    up = sum(1 for c in changes if c > 0.05)
    down = sum(1 for c in changes if c < -0.05)
    if all(abs(c) <= 0.05 for c in changes):
        headline = '主要指数窄幅波动'
    elif up == len(changes):
        headline = '主要指数集体收涨'
    elif down == len(changes):
        headline = '主要指数集体收跌'
    elif up > down:
        headline = '主要指数多数上涨'
    elif down > up:
        headline = '主要指数多数下跌'
    else:
        headline = '主要指数涨跌互现'
    lead = max(current, key=lambda r: r['change_pct'])
    lag = min(current, key=lambda r: r['change_pct'])
    if down == len(changes) and lag['change_pct'] <= -0.5 and len(current) >= 2:
        headline += f'，{lag["name"]}{lag["change_pct"]:+.2f}%领跌'
    elif up == len(changes) and lead['change_pct'] >= 0.5 and len(current) >= 2:
        headline += f'，{lead["name"]}{lead["change_pct"]:+.2f}%领涨'
    elif 0 < up < len(changes) and lead['change_pct'] >= 0.5 and len(current) >= 2:
        headline += f'，{lead["name"]}{lead["change_pct"]:+.2f}%'
    details = []
    if sig['volume_yi']:
        suffix = '（估算）' if sig['estimated'] else ''
        details.append(f'成交额约{sig["volume_yi"] / 10000:.1f}万亿{suffix}')
    if sig['ratio'] is not None:
        details.append(f'涨跌比{sig["ratio"]:.2f}')
    if sig['limit_up'] is not None and sig['limit_down'] is not None:
        details.append(f'涨停{int(sig["limit_up"])}家、跌停{int(sig["limit_down"])}家')
    if sig['level']:
        details.append(f'情绪{sig["level"]}')
    if sig['regime']:
        details.append(f'市场状态：{sig["regime"]}')
    return headline + ('；' + '，'.join(details) if details else '') + '。'


def us_index_rows(report):
    rows = []
    for item in report.get('us_market') or []:
        if not isinstance(item, dict):
            continue
        change = number(item.get('change_pct'))
        if change is None:
            continue
        rows.append({
            'code': str(item.get('code') or ''),
            'name': str(item.get('name') or item.get('code') or '美股指数'),
            'price': number(item.get('price')),
            'prev_close': number(item.get('prev_close')),
            'change': number(item.get('change')),
            'change_pct': change,
            'high': number(item.get('high')),
            'low': number(item.get('low')),
            'date': str(item.get('date') or '').replace('-', ''),
        })
    return rows


def us_session_label(report):
    rows = us_index_rows(report)
    dates = sorted({r['date'] for r in rows if len(r['date']) == 8 and r['date'].isdigit()})
    if not dates:
        return '最近收盘'
    d = dates[-1]
    return f'美东 {d[4:6]}.{d[6:8]} 收盘'


def us_market_comment(report):
    rows = us_index_rows(report)
    if not rows:
        return '隔夜美股数据暂缺。'
    values = [r['change_pct'] for r in rows]
    up = sum(1 for v in values if v > 0.05)
    down = sum(1 for v in values if v < -0.05)
    prefix = '隔夜美股主要指数' if len(rows) >= 3 else '隔夜美股'
    if all(abs(v) <= 0.05 for v in values):
        headline = prefix + '窄幅波动'
    elif up == len(values):
        headline = prefix + '全线上涨'
    elif down == len(values):
        headline = prefix + '全线收跌'
    elif up > down:
        headline = prefix + '多数上涨'
    elif down > up:
        headline = prefix + '多数下跌'
    else:
        headline = prefix + '涨跌互现'
    lead = max(rows, key=lambda r: r['change_pct'])
    lag = min(rows, key=lambda r: r['change_pct'])
    if up == len(values) and lead['change_pct'] >= 0.3:
        headline += f'，{lead["name"]} {lead["change_pct"]:+.2f}% 领涨'
        if lag['change_pct'] <= lead['change_pct'] - 0.3 and len(rows) >= 3:
            headline += f'，{lag["name"]} {lag["change_pct"]:+.2f}% 相对落后'
    elif down == len(values) and lag['change_pct'] <= -0.3:
        headline += f'，{lag["name"]} {lag["change_pct"]:+.2f}% 跌幅居前'
        if lead['change_pct'] >= lag['change_pct'] + 0.3 and len(rows) >= 3:
            headline += f'，{lead["name"]} {lead["change_pct"]:+.2f}% 相对抗跌'
    elif len(rows) >= 2:
        headline += f'，{lead["name"]} {lead["change_pct"]:+.2f}% 领先、{lag["name"]} {lag["change_pct"]:+.2f}% 落后'

    # 风格：纳指/纳指100 与道指对比
    tech = [r for r in rows if r['code'] in ('NDX100', 'IXIC')]
    value_row = next((r for r in rows if r['code'] == 'DJI'), None)
    if tech and value_row and len(rows) >= 3:
        tech_best = max(r['change_pct'] for r in tech)
        if tech_best - value_row['change_pct'] >= 0.3 and tech_best > 0:
            headline += '，科技成长风格更强'
        elif value_row['change_pct'] - tech_best >= 0.3 and value_row['change_pct'] > 0:
            headline += '，价值蓝筹相对占优'

    # 收盘位置：用 (收盘-最低)/(最高-最低) 判断是否收在日内高位/低位
    positions = []
    for r in rows:
        if r['price'] is not None and r['high'] is not None and r['low'] is not None and r['high'] > r['low']:
            positions.append((r['price'] - r['low']) / (r['high'] - r['low']))
    if positions:
        avg_pos = sum(positions) / len(positions)
        if avg_pos >= 0.75:
            headline += '，尾盘接近日内高位'
        elif avg_pos <= 0.25:
            headline += '，尾盘接近日内低位'
        else:
            headline += '，收于日内中枢附近'
    return headline + '。'


US_EXPOSURE_CODES = {'159529', '513650', '513870', '159659', '513500', '513100', '159941'}


def us_holdings_comment(report):
    rows = holdings_rows(report)
    us_rows = [r for r in rows if r['code'] in US_EXPOSURE_CODES]
    if not us_rows:
        if report.get('type') == 'paper':
            return '持仓映射：模拟盘当前无美股直接持仓，隔夜美股主要影响 A 股/港股风险偏好。'
        return '持仓映射：当前持仓无美股直接相关标的。'
    weight = sum(r['weight'] or 0 for r in us_rows)
    names = '、'.join(r['name'] for r in us_rows)
    us_data = us_index_rows(report)
    if us_data:
        avg = sum(r['change_pct'] for r in us_data) / len(us_data)
    else:
        avg = None
    if avg is None:
        effect = '隔夜美股走势会传导至这部分持仓净值'
    elif avg > 0.3:
        effect = '隔夜走强对这部分持仓净值偏正面'
    elif avg < -0.3:
        effect = '隔夜走弱对这部分持仓净值偏负面'
    else:
        effect = '隔夜波动有限，对这部分持仓净值影响中性'
    text = f'持仓映射：美股相关持仓合计 {weight:.1f}%（{names}），{effect}。'
    codes = {r['code'] for r in us_rows}
    premium_names = []
    for s in report.get('scores') or []:
        code = str(s.get('code', ''))
        if code not in codes:
            continue
        premium = number((s.get('premium_info') or {}).get('premium_pct'))
        if premium is not None and premium >= 8.0:
            premium_names.append((premium, code))
    if premium_names:
        text += '部分相关品种溢价偏高，价格波动可能放大，不宜追涨。'
    elif us_data:
        text += '当前相关持仓溢价不高，净值传导相对直接。'
    return text


def brief_notes(report):
    notes = []
    if report.get('preview_note'):
        notes.append(report['preview_note'])
    if report.get('stale_codes'):
        notes.append('行情待更新：' + '、'.join(map(str, report['stale_codes'])) + '；相关数值暂不作操作依据。')
    if (report.get('timing') or {}).get('data_insufficient'):
        notes.append('A股大盘数据不足，市场状态暂不作结论。')
    return notes


def brief_advice(report):
    plan = report.get('plan') or {}
    timing = report.get('timing') or {}
    items = []
    stale = [str(c) for c in (report.get('stale_codes') or [])]
    if stale:
        items.append(f"行情待更新（{'、'.join(stale[:3])}），先核对数据再操作。")
    sell_list = plan.get('sell_list') or []
    buy_list = plan.get('buy_list') or []
    if sell_list:
        s = sell_list[0]
        items.append(f"卖出信号：{s.get('name') or s.get('code', '')}，{s.get('reason') or '按计划执行'}。")
    if buy_list:
        b = buy_list[0]
        items.append(f"买入信号：{b.get('name') or b.get('code', '')}，按计划与仓位上限执行。")
    advice = plan.get('timing_advice') or timing.get('advice') or (report.get('long_term') or {}).get('action')
    if advice:
        items.append(str(advice).rstrip('。') + '。')

    rows = holdings_rows(report)
    if rows:
        active = [r for r in rows if not r['is_stale'] and r['daily_pct'] is not None]
        if active:
            top = max(active, key=lambda r: abs(r['daily_pct']))
            if abs(top['daily_pct']) >= 3.0:
                direction = '上涨' if top['daily_pct'] > 0 else '下跌'
                items.append(f"{top['name']}今日{direction}{abs(top['daily_pct']):.2f}%，为持仓最大波动；长期持有不因单日波动操作。")
        deep = [r for r in rows if not r['is_stale'] and r['pnl_pct'] is not None and r['pnl_pct'] <= -8.0]
        if deep:
            worst = min(deep, key=lambda r: r['pnl_pct'])
            items.append(f"{worst['name']}累计浮亏{abs(worst['pnl_pct']):.1f}%，按既定纪律复核持有逻辑，不盲目补仓。")
        codes = {r['code'] for r in rows}
        premiums = []
        for s in report.get('scores') or []:
            code = str(s.get('code', ''))
            if code not in codes:
                continue
            info = s.get('premium_info') or {}
            premium = number(info.get('premium_pct'))
            if premium is not None and premium >= 8.0:
                premiums.append((premium, code))
        if premiums:
            names = {r['code']: r['name'] for r in rows}
            premiums = sorted(premiums, reverse=True)[:2]
            text = '、'.join(f'{names.get(c, c)}溢价{p:.1f}%' for p, c in premiums)
            items.append(text + '，新资金不追加高溢价品种。')
    if not items:
        items.append('无新增操作信号，按长期计划持有。')
    return list(dict.fromkeys(items))[:3]


def paper_realized(report):
    trades = report.get('executed_trades') or []
    values = [number(t.get('realized_pnl')) for t in trades if isinstance(t, dict)]
    values = [v for v in values if v is not None]
    return len(trades), sum(values)


def _paper_notes(report):
    notes = []
    if report.get('preview_note'):
        notes.append(report['preview_note'])
    if report.get('stale_codes'):
        notes.append('行情待更新：' + '、'.join(map(str, report['stale_codes'])) + '；相关数值暂不作操作依据。')
    return notes


def _render_paper_text(report):
    day = display_day(report.get('date') or (report.get('long_term') or {}).get('as_of'))
    ov = account_overview(report)
    position = f"{ov['position_pct']:.1f}%" if ov['position_pct'] is not None else '—'
    lines = [f'模拟盘日报 | {day}']
    notes = _paper_notes(report)
    if notes:
        lines += ['', *['注：' + n for n in notes]]
    lines += ['', '【账户概况】',
              f"总资产 {money(ov['total_assets'])} · 今日盈亏 {money(ov['daily_pnl'], signed=True)} · 仓位 {position}",
              f"累计盈亏 {money(ov['total_pnl_all'], signed=True)}（{pct(ov['total_pnl_all_pct'])}）"
              f" · 初始资金 {money(ov['initial_capital'])}",
              f"持仓市值 {money(ov['total_value'])} · 可用现金 {money(ov['cash'])}",
              '', '【盈亏明细】',
              f"持仓浮动盈亏 {money(ov['total_pnl'], signed=True)}（{pct(ov['total_pnl_pct'])}）"]
    n_trades, realized = paper_realized(report)
    lines.append(f"今日已实现盈亏 {money(realized, signed=True)}（{n_trades}笔成交）" if n_trades else '今日无成交')
    if ov['dividend_receivable'] is not None:
        lines.append(f"应收分红 {money(ov['dividend_receivable'])}")
    lines += ['', '注：仅为模拟盘账户记录，不构成投资建议。']
    return '\n'.join(lines)


def render_daily_text(report):
    if report.get('type') == 'paper':
        return _render_paper_text(report)
    paper = report.get('type') == 'paper'
    title = '模拟盘日报' if paper else 'A股量化日报'
    day = display_day(report.get('date') or (report.get('long_term') or {}).get('as_of'))
    ov = account_overview(report)
    lines = [f'{title} | {day}']
    notes = brief_notes(report)
    if notes:
        lines += ['', *['注：' + n for n in notes]]

    position = f"{ov['position_pct']:.1f}%" if ov['position_pct'] is not None else '—'
    lines += ['', '【账户概况】',
              f"总资产 {money(ov['total_assets'])} · 今日盈亏 {money(ov['daily_pnl'], signed=True)} · 仓位 {position}"]
    if paper:
        lines.append(f"累计盈亏 {money(ov['total_pnl_all'], signed=True)}（{pct(ov['total_pnl_all_pct'])}）"
                     f" · 持仓市值 {money(ov['total_value'])} · 可用现金 {money(ov['cash'])}")
    else:
        lines.append(f"今年盈亏 {money(ov['total_pnl_all'], signed=True)}（{pct(ov['total_pnl_all_pct'])}）"
                     f" · 累计总盈亏 {money(ov['lifetime_pnl'], signed=True)}")
        lines.append(f"持仓市值 {money(ov['total_value'])} · 持仓成本 {money(ov['cost'])} · 可用现金 {money(ov['cash'])}")

    lines += ['', '【持仓明细】']
    rows = holdings_rows(report)
    if not rows:
        lines.append('暂无持仓数据')
    for r in rows:
        stale = r['is_stale']
        daily = '—' if stale or r['daily_pct'] is None else pct(r['daily_pct'])
        daily_pnl = '—' if stale or r['daily_pnl'] is None else money(r['daily_pnl'], signed=True)
        weight = f" · 占比{r['weight']:.1f}%" if r['weight'] is not None else ''
        flag = ' [待更新]' if stale else ''
        lines.append(f"{r['name']}({r['code']}) {shares_text(r['shares'])}股 · 现价{price_text(r['price'], r['code'])}"
                     f" · 今日{daily}（{daily_pnl}） · 累计{money(r['pnl'], signed=True)}（{pct(r['pnl_pct'])}）{weight}{flag}")

    lines += ['', '【A股大盘】']
    indices = a_share_indices(report)
    if indices:
        lines.append(' · '.join(
            f"{r['name']} {pct(r['change_pct']) if r['current'] and r['change_pct'] is not None else '待更新'}"
            for r in indices))
    if not indices:
        lines.append('A股指数数据待更新。')
    elif any(r['current'] for r in indices):
        lines.append(a_share_comment(report))

    lines += ['', '【隔夜美股】']
    us_rows = us_index_rows(report)
    if us_rows:
        lines.append(' · '.join(f"{r['name']} {pct(r['change_pct'])}" for r in us_rows)
                     + f"（{us_session_label(report)}）")
        lines.append(us_market_comment(report))
        lines.append(us_holdings_comment(report))
    else:
        lines.append('隔夜美股数据暂缺。')

    lines += ['', '【今日建议】']
    lines += ['- ' + item for item in brief_advice(report)]
    lines += ['', '注：仅为个人账户复盘简报，不构成投资建议。']
    return '\n'.join(lines)


_HTML_STYLE = '''<style>
*{box-sizing:border-box}
body{margin:0;background:#f3f5f8;color:#1f2937;font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",Arial,sans-serif}
main{max-width:720px;margin:0 auto;padding:28px 16px 36px}
.hero{padding:2px 4px 16px}
.eyebrow{font-size:11px;letter-spacing:2.4px;color:#7c8aa0;font-weight:700}
.hero-line{display:flex;justify-content:space-between;align-items:baseline;gap:16px;margin-top:6px}
h1{font-size:25px;line-height:1.25;margin:0;letter-spacing:.5px;color:#17324d}
.date{font-size:13px;color:#7c8aa0;white-space:nowrap}
.card{background:#fff;border:1px solid #e7ebf0;border-radius:14px;padding:20px 22px;margin-bottom:14px;min-width:0}
.kpis{display:grid;grid-template-columns:repeat(4,1fr)}
.kpi{padding:2px 16px;border-left:1px solid #eef1f5;min-width:0}
.kpi:first-child{border-left:0;padding-left:0}
.kpi .label{font-size:12px;color:#7c8aa0}
.kpi .value{font-size:22px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums;white-space:nowrap;letter-spacing:-.3px}
.kpi .sub{font-size:11px;color:#8a94a6;margin-top:2px;font-variant-numeric:tabular-nums;white-space:nowrap}
.meta{display:flex;flex-wrap:wrap;gap:4px 18px;margin-top:16px;padding-top:13px;border-top:1px solid #eef1f5;font-size:12px;color:#6b7688;font-variant-numeric:tabular-nums}
.meta b{font-weight:600;color:#3c4a5c}
.shead{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin-bottom:12px}
h2{font-size:15px;margin:0;color:#17324d;letter-spacing:.2px}
.snote{font-size:11px;color:#8a94a6}
.table-wrap{overflow-x:auto;max-width:100%;-webkit-overflow-scrolling:touch}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th{font-size:11px;font-weight:500;color:#8a94a6;padding:0 8px 10px;text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left;padding-left:0;width:35%}
th:last-child,td:last-child{padding-right:0}
td{padding:11px 8px;border-top:1px solid #eef1f5;text-align:right;white-space:nowrap;font-size:13px}
.hname{font-weight:600;color:#1f2937}
.sub{font-size:11px;color:#8a94a6;margin-top:2px}
.empty{text-align:center!important;color:#8a94a6;padding:18px 0!important}
.up{color:#d4484f}.down{color:#1e8e6e}.flat{color:#6b7688}
.tag{display:inline-block;font-size:10px;font-weight:400;color:#a06a1b;background:#fff3df;border-radius:4px;padding:0 4px;margin-left:4px;vertical-align:1px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px}
.two>*{min-width:0}
.two .card{margin-bottom:0}
.mhead{display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:12px}
.mdate{font-size:11px;color:#8a94a6;white-space:nowrap}
.mgrid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.mitem{background:#f7f9fb;border-radius:9px;padding:9px 10px;min-width:0}
.mitem .n{font-size:11px;color:#7c8aa0;white-space:nowrap}
.mitem .v{font-size:16px;font-weight:700;margin-top:1px;font-variant-numeric:tabular-nums;white-space:nowrap}
.mitem .p{font-size:10px;color:#8a94a6;margin-top:1px;font-variant-numeric:tabular-nums;white-space:nowrap}
.comment{font-size:12px;line-height:1.7;color:#5d6878;margin:12px 0 0}
.comment+.comment{margin-top:5px}
.advice ul{margin:0;padding:0;list-style:none}
.advice li{position:relative;padding:8px 0 8px 18px;font-size:13px;line-height:1.65;border-top:1px solid #eef1f5}
.advice li:first-child{border-top:0;padding-top:2px}
.advice li:before{content:"";position:absolute;left:2px;top:15px;width:6px;height:6px;border-radius:50%;background:#3a6b99}
.advice li:first-child:before{top:9px}
.notice{background:#fff7e8;border:1px solid #f0e0bd;color:#826425;border-radius:10px;padding:9px 13px;font-size:12px;margin-bottom:12px}
footer{font-size:11px;color:#8e9aaa;padding:2px 6px 0}
@media(max-width:560px){
main{padding:18px 12px 28px}
.card{padding:16px 14px;border-radius:12px}
.hero-line{flex-direction:column;gap:2px}
h1{font-size:22px}
.kpis{grid-template-columns:repeat(2,1fr);row-gap:14px}
.kpi{padding:0 12px;border-left:1px solid #eef1f5}
.kpi:nth-child(odd){border-left:0;padding-left:0}
.kpi .value{font-size:19px}
.two{grid-template-columns:1fr}
.hide-sm{display:none}
th:first-child,td:first-child{width:auto}
th,td{padding-left:5px;padding-right:5px;font-size:12px}
.kpi .value{font-size:18px}
}
@media(max-width:380px){
.kpi .value{font-size:16px}
.mitem .v{font-size:14px}
}
</style>'''


def _render_paper_html(report):
    e = lambda value: html.escape(str(value))
    day_raw = report.get('date') or (report.get('long_term') or {}).get('as_of') or ''
    day = display_day(day_raw)
    date_text = f'{day} · 收盘' if day else '收盘'
    ov = account_overview(report)
    position = f"{ov['position_pct']:.1f}%" if ov['position_pct'] is not None else '—'
    notes = _paper_notes(report)
    n_trades, realized = paper_realized(report)
    realized_val = money(realized, signed=True) if n_trades else '—'
    realized_sub = f'{n_trades}笔成交' if n_trades else '今日无成交'

    parts = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<title>模拟盘日报 · {e(day)}</title>', _HTML_STYLE,
        '</head><body><main>',
        '<header class="hero"><div class="eyebrow">PAPER ACCOUNT</div>'
        f'<div class="hero-line"><h1>模拟盘日报</h1><div class="date">{e(date_text)}</div></div></header>',
    ]
    parts += [f'<div class="notice">{e(n)}</div>' for n in notes]

    parts += [
        '<section class="card"><div class="kpis">',
        f'<div class="kpi"><div class="label">总资产</div><div class="value">{e(money(ov["total_assets"]))}</div>'
        f'<div class="sub">持仓市值 {e(money(ov["total_value"]))}</div></div>',
        f'<div class="kpi"><div class="label">今日盈亏</div>'
        f'<div class="value {tone(ov["daily_pnl"])}">{e(money(ov["daily_pnl"], signed=True))}</div>'
        '<div class="sub">按收盘价估值</div></div>',
        f'<div class="kpi"><div class="label">累计盈亏</div>'
        f'<div class="value {tone(ov["total_pnl_all"])}">{e(money(ov["total_pnl_all"], signed=True))}</div>'
        f'<div class="sub">{e(pct(ov["total_pnl_all_pct"]))} · 相对初始资金</div></div>',
        f'<div class="kpi"><div class="label">仓位</div><div class="value">{e(position)}</div>'
        f'<div class="sub">可用现金 {e(money(ov["cash"]))}</div></div>',
        '</div></section>',
    ]

    parts += [
        '<section class="card"><div class="shead"><h2>盈亏明细</h2>'
        f'<span class="snote">{e(date_text)}</span></div>',
        '<div class="mgrid">',
        f'<div class="mitem"><div class="n">持仓浮动盈亏</div>'
        f'<div class="v {tone(ov["total_pnl"])}">{e(money(ov["total_pnl"], signed=True))}</div>'
        f'<div class="p">{e(pct(ov["total_pnl_pct"]))}</div></div>',
        f'<div class="mitem"><div class="n">今日已实现盈亏</div>'
        f'<div class="v {tone(realized) if n_trades else "flat"}">{e(realized_val)}</div>'
        f'<div class="p">{e(realized_sub)}</div></div>',
        f'<div class="mitem"><div class="n">应收分红</div>'
        f'<div class="v">{e(money(ov["dividend_receivable"]))}</div>'
        '<div class="p">已确认待到账</div></div>',
        f'<div class="mitem"><div class="n">初始资金</div>'
        f'<div class="v">{e(money(ov["initial_capital"]))}</div>'
        '<div class="p">虚拟账户</div></div>',
        '</div></section>',
        '<footer>数据来源：当日收盘行情 · 模拟盘与实盘完全隔离，仅供策略验证，不构成投资建议。</footer>',
        '</main></body></html>',
    ]
    return ''.join(parts)


def render_daily_html(report):
    if report.get('type') == 'paper':
        return _render_paper_html(report)
    e = lambda value: html.escape(str(value))
    paper = report.get('type') == 'paper'
    title = '模拟盘日报' if paper else 'A股量化日报'
    day_raw = report.get('date') or (report.get('long_term') or {}).get('as_of') or ''
    day = display_day(day_raw)
    date_text = f'{day} · 收盘' if day else '收盘'
    ov = account_overview(report)
    rows = holdings_rows(report)
    indices = a_share_indices(report)
    us_rows = us_index_rows(report)
    notes = brief_notes(report)
    advice = brief_advice(report)

    if paper:
        pnl_label = '累计盈亏'
    else:
        pnl_label = '今年盈亏' if ov['lifetime_pnl'] is not None else '今年总盈亏'
    position = f"{ov['position_pct']:.1f}%" if ov['position_pct'] is not None else '—'
    meta = []
    if ov['cost'] is not None:
        meta.append(f"持仓成本 <b>{e(money(ov['cost']))}</b>")
    if paper:
        if ov['initial_capital'] is not None:
            meta.append(f"初始资金 <b>{e(money(ov['initial_capital']))}</b>")
    elif ov['lifetime_pnl'] is not None:
        meta.append(f"累计总盈亏（2024年入市至今） "
                    f"<b class=\"{tone(ov['lifetime_pnl'])}\">{e(money(ov['lifetime_pnl'], signed=True))}</b>")

    parts = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<title>{e(title)} · {e(day)}</title>', _HTML_STYLE,
        '</head><body><main>',
        '<header class="hero"><div class="eyebrow">DAILY BRIEF</div>'
        f'<div class="hero-line"><h1>{e(title)}</h1><div class="date">{e(date_text)}</div></div></header>',
    ]
    parts += [f'<div class="notice">{e(n)}</div>' for n in notes]

    # 1) Account overview
    parts += [
        '<section class="card"><div class="kpis">',
        f'<div class="kpi"><div class="label">总资产</div><div class="value">{e(money(ov["total_assets"]))}</div>'
        f'<div class="sub">持仓市值 {e(money(ov["total_value"]))}</div></div>',
        f'<div class="kpi"><div class="label">今日盈亏</div>'
        f'<div class="value {tone(ov["daily_pnl"])}">{e(money(ov["daily_pnl"], signed=True))}</div>'
        '<div class="sub">按收盘价估值</div></div>',
        f'<div class="kpi"><div class="label">{e(pnl_label)}</div>'
        f'<div class="value {tone(ov["total_pnl_all"])}">{e(money(ov["total_pnl_all"], signed=True))}</div>'
        f'<div class="sub">{e(pct(ov["total_pnl_all_pct"]))}</div></div>',
        f'<div class="kpi"><div class="label">仓位</div><div class="value">{e(position)}</div>'
        f'<div class="sub">可用现金 {e(money(ov["cash"]))}</div></div>',
        '</div>',
        (f'<div class="meta">{"".join(f"<span>{m}</span>" for m in meta)}</div>' if meta else ''),
        '</section>',
    ]

    # 2) Holdings
    parts += [
        '<section class="card"><div class="shead"><h2>持仓明细</h2>'
        f'<span class="snote">按市值排序 · 共 {len(rows)} 只</span></div>',
        '<div class="table-wrap"><table><thead><tr><th>标的</th><th class="hide-sm">股数</th>'
        '<th class="hide-sm">现价</th><th>今日</th><th>今日盈亏</th><th>累计盈亏</th></tr></thead><tbody>',
    ]
    if not rows:
        parts.append('<tr><td colspan="6" class="empty">暂无持仓数据</td></tr>')
    for r in rows:
        stale = r['is_stale']
        daily_cls = 'flat' if stale else tone(r['daily_pct'])
        daily_txt = '—' if stale or r['daily_pct'] is None else pct(r['daily_pct'])
        daily_pnl_txt = '—' if stale or r['daily_pnl'] is None else money(r['daily_pnl'], signed=True)
        cum_txt = money(r['pnl'], signed=True)
        cum_pct_txt = pct(r['pnl_pct'])
        weight = f" · 占比{r['weight']:.1f}%" if r['weight'] is not None else ''
        flag = ' <span class="tag">待更新</span>' if stale else ''
        parts.append(
            f'<tr><td><div class="hname">{e(r["name"])}{flag}</div>'
            f'<div class="sub">{e(r["code"])}{e(weight)}</div></td>'
            f'<td class="hide-sm">{e(shares_text(r["shares"]))}</td>'
            f'<td class="hide-sm">{e(price_text(r["price"], r["code"]))}</td>'
            f'<td class="{daily_cls}">{e(daily_txt)}</td>'
            f'<td class="{daily_cls}">{e(daily_pnl_txt)}</td>'
            f'<td><span class="{tone(r["pnl"])}">{e(cum_txt)}</span><div class="sub">{e(cum_pct_txt)}</div></td></tr>'
        )
    parts.append('</tbody></table></div></section>')

    # 3) Market: A-share today + US overnight
    parts.append('<section class="two">')
    parts.append(
        '<div class="card"><div class="mhead"><h2>A股 · 今日</h2>'
        f'<span class="mdate">{e(day)} 收盘</span></div><div class="mgrid">'
    )
    if indices:
        for r in indices:
            if r['current'] and r['change_pct'] is not None:
                value_txt, cls = pct(r['change_pct']), tone(r['change_pct'])
            else:
                value_txt, cls = '待更新', 'flat'
            parts.append(f'<div class="mitem"><div class="n">{e(r["name"])}</div>'
                         f'<div class="v {cls}">{e(value_txt)}</div></div>')
    else:
        parts.append('<div class="mitem"><div class="n">主要指数</div><div class="v flat">待更新</div></div>')
    parts.append(f'</div><p class="comment">{e(a_share_comment(report))}</p></div>')

    parts.append(
        '<div class="card"><div class="mhead"><h2>美股 · 隔夜</h2>'
        f'<span class="mdate">{e(us_session_label(report))}</span></div>'
    )
    if us_rows:
        parts.append('<div class="mgrid">')
        for r in us_rows:
            sub_parts = []
            if r['price'] is not None:
                sub_parts.append(f"{r['price']:,.2f}")
            if r['change'] is not None:
                sub_parts.append(f"{r['change']:+,.2f}")
            sub_line = ' · '.join(sub_parts)
            sub_html = f'<div class="p">{e(sub_line)}</div>' if sub_line else ''
            parts.append(f'<div class="mitem"><div class="n">{e(r["name"])}</div>'
                         f'<div class="v {tone(r["change_pct"])}">{e(pct(r["change_pct"]))}</div>'
                         f'{sub_html}</div>')
        parts.append('</div>')
    else:
        parts.append('<div class="mgrid"><div class="mitem"><div class="n">道琼斯 / 标普500 / 纳斯达克</div>'
                     '<div class="v flat">数据暂缺</div></div></div>')
    parts.append(f'<p class="comment">{e(us_market_comment(report))}</p>')
    if us_rows:
        parts.append(f'<p class="comment">{e(us_holdings_comment(report))}</p>')
    parts.append('</div></section>')

    # 4) Short suggestions
    parts.append('<section class="card advice"><h2>今日建议</h2><ul>')
    parts += [f'<li>{e(item)}</li>' for item in advice]
    parts.append('</ul></section>')
    parts.append('<footer>数据来源：当日收盘行情 · 本简报仅供个人复盘，不构成投资建议。</footer>')
    parts.append('</main></body></html>')
    return ''.join(parts)
