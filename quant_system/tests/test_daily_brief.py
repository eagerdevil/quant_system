import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from daily_brief import brief_advice, holdings_rows, market_snapshot, render_daily_html, render_daily_text


def _holding(code='159529', name='标普消费ETF景顺', shares=1000, cost=1.20, price=1.30,
             prev_close=1.29, pnl=None, pnl_pct=None, daily_pnl=None, daily_pnl_pct=None,
             weight=20.0, **extra):
    return dict(code=code, name=name, shares=shares, cost=cost, price=price,
                prev_close=prev_close, value=price * shares,
                pnl=(price - cost) * shares if pnl is None else pnl,
                pnl_pct=(price / cost - 1) * 100 if pnl_pct is None else pnl_pct,
                daily_pnl=(price - prev_close) * shares if daily_pnl is None else daily_pnl,
                daily_pnl_pct=(price / prev_close - 1) * 100 if daily_pnl_pct is None else daily_pnl_pct,
                weight=weight, **extra)


def _report(**extra):
    report = {
        'date': '20261224',
        'portfolio': {
            'holdings': [_holding()],
            'available_cash': 500.0,
            'total_value': 1300.0,
            'total_cost': 1200.0,
            'total_assets': 1800.0,
            'total_daily_pnl': 10.0,
            'cash_ratio': 27.8,
            'total_pnl_all': -50.0,
            'total_pnl_all_pct': -1.5,
            'lifetime_pnl': -300.0,
        },
        'market_snapshot': [
            {'code': '000001', 'name': '上证指数', 'date': '20261224', 'change_pct': 0.14},
            {'code': '399001', 'name': '深证成指', 'date': '20261224', 'change_pct': 0.39},
            {'code': '399006', 'name': '创业板指', 'date': '20261224', 'change_pct': 0.48},
            {'code': '000300', 'name': '沪深300', 'date': '20261224', 'change_pct': 0.0},
        ],
        'timing': {'regime_name': '震荡整理',
                   'sentiment': {'level': '中性', 'estimated': True,
                                 'signals': {'成交额(亿)': 12000, '涨跌比': 0.65,
                                             '涨停家数': 32, '跌停家数': 23}}},
        'us_market': [
            {'code': 'DJI', 'name': '道琼斯', 'price': 50106.46, 'change': 325.23,
             'change_pct': 0.65, 'high': 50118.84, 'low': 49794.08, 'date': '20261223'},
            {'code': 'SPX', 'name': '标普500', 'price': 7378.44, 'change': 60.37,
             'change_pct': 0.82, 'high': 7380.31, 'low': 7301.82, 'date': '20261223'},
            {'code': 'IXIC', 'name': '纳斯达克', 'price': 25028.96, 'change': 282.98,
             'change_pct': 1.14, 'high': 25039.29, 'low': 24659.30, 'date': '20261223'},
            {'code': 'NDX100', 'name': '纳斯达克100', 'price': 27865.04, 'change': 336.78,
             'change_pct': 1.22, 'high': 27879.91, 'low': 27413.82, 'date': '20261223'},
        ],
        'plan': {'timing_advice': '今天以观察为主；没有已满足条件的加仓候选',
                 'buy_list': [], 'sell_list': []},
        'scores': [],
    }
    report.update(extra)
    return report


def test_snapshot_uses_consecutive_closes_and_preserves_stale_date():
    snapshot = market_snapshot({'000300': {'name': '沪深300', 'data': [
        {'date': '2026-10-13', 'close': 100}, {'date': '2026-10-14', 'close': 101},
        {'date': '2026-10-16', 'close': 150}]}}, '20261015')
    assert snapshot[0]['date'] == '20261014'
    report = {'date': '20261015', 'market_snapshot': snapshot}
    text = render_daily_text(report)
    assert '沪深300 待更新' in text
    assert '+1.0%' not in text


def test_no_watchlist_and_no_scores_in_brief():
    report = _report(scores=[
        {'code': '510300', 'name': '观察池ETF', 'score': 93.7, 'grade': 'A_强烈买入',
         'is_watchlist': True, 'is_holding': False, 'blended_technical': 93.7},
    ])
    html = render_daily_html(report)
    text = render_daily_text(report)
    for doc in (html, text):
        assert 'ETF 观察池' not in doc and 'ETF观察池' not in doc
        assert '技术分' not in doc and '评分' not in doc
        assert '93.7' not in doc
        assert '观察池ETF' not in doc and '强烈买入' not in doc


def test_account_overview_and_holdings_are_rendered():
    report = _report(portfolio=dict(_report()['portfolio'], holdings=[
        _holding(code='159529', name='标普消费ETF景顺', shares=1000, cost=1.20,
                 price=1.30, prev_close=1.29, weight=72.2),
        _holding(code='601601', name='中国太保', shares=100, cost=32.0, price=30.9,
                 prev_close=31.4, weight=27.8),
    ]))
    html = render_daily_html(report)
    text = render_daily_text(report)
    for doc in (html, text):
        assert '总资产' in doc and '今日盈亏' in doc and '今年盈亏' in doc
        assert '累计总盈亏' in doc and '-300.00元' in doc
        assert '标普消费ETF景顺' in doc and '中国太保' in doc
        assert '+0.78%' in doc and '-1.59%' in doc  # daily pct of the two holdings
    rows = holdings_rows(report)
    assert [r['code'] for r in rows] == ['601601', '159529']  # sorted by market value
    assert rows[0]['pnl_pct'] < 0


def test_market_sections_cover_a_share_and_us_overnight():
    html = render_daily_html(_report())
    text = render_daily_text(_report())
    for doc in (html, text):
        assert '上证指数' in doc and '+0.14%' in doc
        assert '创业板指' in doc and '+0.48%' in doc
        assert '主要指数多数上涨' in doc
        assert '成交额约1.2万亿（估算）' in doc
        assert '道琼斯' in doc and '+0.65%' in doc
        assert '纳斯达克' in doc and '+1.14%' in doc
        assert '纳斯达克100' in doc and '+1.22%' in doc
        assert '美东 12.23 收盘' in doc
        assert '隔夜美股主要指数全线上涨' in doc
        assert '纳斯达克100 +1.22% 领涨' in doc
        assert '道琼斯 +0.65% 相对落后' in doc
        assert '科技成长风格更强' in doc
        assert '尾盘接近日内高位' in doc
        assert '持仓映射：美股相关持仓合计 20.0%' in doc
        assert '合计 20.0%（标普消费ETF景顺）' in doc
    assert '50,106.46 · +325.23' in html
    assert '27,865.04 · +336.78' in html


def test_us_market_missing_is_handled_gracefully():
    report = _report(us_market=[])
    html = render_daily_html(report)
    text = render_daily_text(report)
    for doc in (html, text):
        assert '隔夜美股数据暂缺' in doc
        assert 'None' not in doc


def test_advice_is_brief_and_data_driven():
    report = _report()
    report['portfolio']['holdings'].append(_holding(
        code='513870', name='纳指ETF', shares=100, cost=1.8, price=1.7, prev_close=1.7,
        pnl=-10.0, pnl_pct=-5.56, daily_pnl_pct=0.0, weight=10.0))
    report['scores'] = [{'code': '513870', 'name': '513870',
                         'premium_info': {'premium_pct': 17.7, 'data_source': 'iopv'}}]
    advice = brief_advice(report)
    assert 1 <= len(advice) <= 3
    assert any('观察' in item for item in advice)
    assert any('溢价17.7%' in item for item in advice)
    assert not any('评分' in item or '技术分' in item for item in advice)


def test_html_escapes_dynamic_content():
    report = _report()
    report['portfolio']['holdings'] = [_holding(name='<script>alert(1)</script>')]
    rendered = render_daily_html(report)
    assert '<script>' not in rendered and '&lt;script&gt;' in rendered


def test_minimal_report_does_not_render_none():
    rendered = render_daily_html({'date': '20261015'})
    text = render_daily_text({'date': '20261015'})
    assert 'None' not in rendered and 'None' not in text
    assert '暂无持仓数据' in rendered


def test_paper_brief_only_reports_account_overview_and_pnl():
    report = {
        'date': '20261224',
        'type': 'paper',
        'account': {'initial_capital': 500000.0, 'total_assets': 491810.14,
                    'total_return_pct': -1.64},
        'portfolio': {
            'holdings': [_holding(name='标普消费ETF景顺', shares=1000)],
            'available_cash': 311048.84, 'total_value': 180207.10,
            'total_cost': 181036.99, 'total_assets': 491810.14,
            'total_pnl': -829.89, 'total_pnl_pct': -0.46,
            'total_daily_pnl': -65.09, 'cash_ratio': 63.2457,
            'total_pnl_all': -8189.86, 'total_pnl_all_pct': -1.64,
            'dividend_receivable': 554.20,
        },
        'executed_trades': [{'realized_pnl': 41.81}, {'realized_pnl': 2.29}],
        'market_snapshot': _report()['market_snapshot'],
        'us_market': _report()['us_market'],
        'timing': _report()['timing'],
        'plan': _report()['plan'],
        'scores': [{'code': '510300', 'name': '观察池ETF', 'score': 99,
                    'grade': 'A_强烈买入', 'is_watchlist': True}],
    }
    html = render_daily_html(report)
    text = render_daily_text(report)
    for doc in (html, text):
        assert '总资产' in doc and '491,810.14' in doc
        assert '今日盈亏' in doc and '-65.09元' in doc
        assert '累计盈亏' in doc and '-8,189.86元' in doc and '-1.64%' in doc
        assert '持仓浮动盈亏' in doc and '-829.89元' in doc
        assert '今日已实现盈亏' in doc and '+44.10元' in doc and '2笔成交' in doc
        assert '应收分红' in doc and '554.20元' in doc
        # 模拟盘日报不再包含持仓明细、大盘、建议、观察池/评分
        assert '标普消费ETF景顺' not in doc
        assert 'A股' not in doc and '美股' not in doc and '今日建议' not in doc
        assert '观察池ETF' not in doc and '评分' not in doc and '技术分' not in doc
        assert '99.0' not in doc
    assert '<table' not in html
    assert 'PAPER ACCOUNT' in html


def test_tencent_us_index_parser():
    from data_engine import _parse_tencent_us_indices
    fields = ['0'] * 35
    fields[0], fields[1], fields[2] = '200', '道琼斯', '.DJI'
    fields[3], fields[4] = '50106.46', '49781.23'
    fields[30], fields[31], fields[32] = '2026-12-23 16:35:03', '325.23', '0.65'
    fields[33], fields[34] = '50118.84', '49794.08'
    rows = _parse_tencent_us_indices('v_usDJI="' + '~'.join(fields) + '";')
    assert rows == [{'code': 'DJI', 'name': '道琼斯', 'price': 50106.46,
                     'prev_close': 49781.23, 'change': 325.23, 'change_pct': 0.65,
                     'high': 50118.84, 'low': 49794.08, 'date': '20261223',
                     'source': 'tencent'}]
