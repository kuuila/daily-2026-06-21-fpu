// Fermi-Pasta-Ulam-Tsingou Problem (1955)
// 能量均分定理的破灭 — 非线性弹簧链的准周期回归
// Reference: Fermi, Pasta, Ulam, Tsingou (1955)
#include <SFML/Graphics.hpp>
#include <cmath>
#include <vector>
#include <iostream>
#include <iomanip>
#include <fstream>

using namespace std;

const int N = 32;           // 质量点数
const int STEPS = 50000;    // 模拟步数
const double DT = 0.1;      // 时间步长
const double ALPHA = 0.25;  // 非线性系数 (FPU-α模型)
const double K = 1.0;       // 弹簧刚度

// Verlet 积分
void step_verlet(vector<double>& x, vector<double>& v, vector<double>& a, double dt) {
    for (int i = 0; i < N; i++) x[i] += v[i] * dt + 0.5 * a[i] * dt * dt;
    vector<double> a_new(N, 0.0);
    for (int i = 1; i < N-1; i++) {
        double dx_p = x[i+1] - x[i];
        double dx_m = x[i] - x[i-1];
        double fx_p = K * (dx_p + ALPHA * dx_p * dx_p);
        double fx_m = K * (dx_m + ALPHA * dx_m * dx_m);
        a_new[i] = fx_p - fx_m;
    }
    for (int i = 0; i < N; i++) v[i] += 0.5 * (a[i] + a_new[i]) * dt;
    a.swap(a_new);
}

// 计算各模式能量
vector<double> mode_energies(const vector<double>& x, const vector<double>& v) {
    vector<double> E(N/2, 0.0);
    for (int m = 1; m < N/2; m++) {
        double cx = 0, sx = 0, cv = 0, sv = 0;
        for (int i = 0; i < N; i++) {
            double phi = 2.0 * M_PI * m * i / N;
            cx += x[i] * cos(phi);
            sx += x[i] * sin(phi);
            cv += v[i] * cos(phi);
            sv += v[i] * sin(phi);
        }
        E[m-1] = 0.5 * (cx*cx + sx*sx + cv*cv + sv*sv);
    }
    return E;
}

// 绘制模式能量时序图
void draw_energy_waveform(sf::RenderWindow& win, const vector<double>& E,
                          int w, int h, float scale) {
    int M = min((int)E.size(), N/2-1);
    sf::VertexArray lines(sf::Lines, (M-1)*2);
    double emax = 0;
    for (int i = 0; i < M; i++) emax = max(emax, fabs(E[i]));
    if (emax < 1e-10) emax = 1;
    for (int i = 0; i < M-1; i++) {
        float x1 = (i/(float)M) * w;
        float y1 = h/2 - (E[i]/emax)*(h/2-10)*scale;
        float x2 = ((i+1)/(float)M) * w;
        float y2 = h/2 - (E[i+1]/emax)*(h/2-10)*scale;
        lines[i*2].position = {x1, y1};
        lines[i*2+1].position = {x2, y2};
        sf::Color c = (E[i] > 0) ? sf::Color(80,200,255) : sf::Color(255,80,120);
        lines[i*2].color = c; lines[i*2+1].color = c;
    }
    win.draw(lines);
}

// 绘制模式能量柱状图
void draw_mode_histogram(sf::RenderWindow& win, const vector<double>& E,
                          int x, int y, int w, int h) {
    int M = min((int)E.size(), N/2-1);
    double emax = 0;
    for (int i = 0; i < M; i++) emax = max(emax, fabs(E[i]));
    if (emax < 1e-10) emax = 1;
    sf::VertexArray bars(sf::Quads, M*4);
    for (int i = 0; i < M; i++) {
        float bar_h = (fabs(E[i])/emax) * (h-20);
        int xi = x + (i * w / M);
        int x2 = x + ((i+1) * w / M) - 1;
        bars[i*4+0].position = {(float)xi, (float)(y+h)};
        bars[i*4+1].position = {(float)xi, (float)(y+h - bar_h)};
        bars[i*4+2].position = {(float)x2, (float)(y+h - bar_h)};
        bars[i*4+3].position = {(float)x2, (float)(y+h)};
        sf::Color c((sf::Uint8)(80 + i*120/M), (sf::Uint8)(200 - i*100/M), 255);
        bars[i*4+0].color = c; bars[i*4+1].color = c;
        bars[i*4+2].color = c; bars[i*4+3].color = c;
    }
    win.draw(bars);
}

int main() {
    vector<double> x(N, 0.0), v(N, 0.0), a(N, 0.0);
    
    // 初始激发：只激发模式1 (最低模式)
    for (int i = 0; i < N; i++) {
        x[i] = 0.5 * sin(2.0 * M_PI * i / N);
    }
    
    // 初始化加速度
    for (int i = 1; i < N-1; i++) {
        double dx_p = x[i+1] - x[i];
        double dx_m = x[i] - x[i-1];
        a[i] = K * (dx_p + ALPHA * dx_p * dx_p) - K * (dx_m + ALPHA * dx_m * dx_m);
    }
    
    // 记录模式能量时间序列
    vector<vector<double>> energy_history;
    const int RECORD_STEPS = 10;
    const int MAX_SNAPSHOTS = 400;
    
    for (int s = 0; s < STEPS; s++) {
        step_verlet(x, v, a, DT);
        if (s % RECORD_STEPS == 0) {
            energy_history.push_back(mode_energies(x, v));
            if (energy_history.size() > MAX_SNAPSHOTS) energy_history.erase(energy_history.begin());
        }
    }
    
    cout << "=== FPU Simulation Complete ===" << endl;
    cout << "Mode energies at start:" << endl;
    for (int i = 0; i < min(8, (int)energy_history[0].size()); i++)
        cout << "  Mode " << i+1 << ": " << fixed << setprecision(4) << energy_history[0][i] << endl;
    cout << "Mode energies at end:" << endl;
    for (int i = 0; i < min(8, (int)energy_history.back().size()); i++)
        cout << "  Mode " << i+1 << ": " << fixed << setprecision(4) << energy_history.back()[i] << endl;
    
    // === SFML Visualization ===
    sf::RenderWindow window(sf::VideoMode(1200, 800), "Fermi-Pasta-Ulam-Tsingou: Energy Recurrence", sf::Style::Close);
    window.setFramerateLimit(30);
    
    // 预渲染能量演化热图
    sf::Texture heatmap_tex;
    int hm_w = 600, hm_h = 400;
    heatmap_tex.create(hm_w, hm_h);
    sf::Uint8* pixels = new sf::Uint8[hm_w * hm_h * 4];
    
    for (int row = 0; row < hm_h; row++) {
        int snap_idx = row * energy_history.size() / hm_h;
        const vector<double>& E = energy_history[min(snap_idx, (int)energy_history.size()-1)];
        double emax = 0;
        for (double e : E) emax = max(emax, fabs(e));
        if (emax < 1e-10) emax = 1;
        int M = min((int)E.size(), N/2-1);
        for (int col = 0; col < hm_w; col++) {
            int m = col * M / hm_w;
            double eval = fabs(E[m]) / emax;
            int idx = (row * hm_w + col) * 4;
            // 青色热图：能量强度映射
            pixels[idx]   = (sf::Uint8)(eval * 60);      // R
            pixels[idx+1] = (sf::Uint8)(eval * 180);    // G
            pixels[idx+2] = (sf::Uint8)(eval * 255);    // B
            pixels[idx+3] = 255;
        }
    }
    heatmap_tex.update(pixels);
    delete[] pixels;
    
    sf::Sprite heatmap_sprite(heatmap_tex);
    
    bool show_heatmap = true;
    bool show_waveform = false;
    int current_snapshot = (int)energy_history.size() - 1;
    
    while (window.isOpen()) {
        sf::Event ev;
        while (window.pollEvent(ev)) {
            if (ev.type == sf::Event::Closed) window.close();
            if (ev.type == sf::Event::KeyPressed) {
                if (ev.key.code == sf::Keyboard::Space) show_heatmap = !show_heatmap;
                if (ev.key.code == sf::Keyboard::W) show_waveform = !show_waveform;
                if (ev.key.code == sf::Keyboard::Left)
                    current_snapshot = max(0, current_snapshot - 5);
                if (ev.key.code == sf::Keyboard::Right)
                    current_snapshot = min((int)energy_history.size()-1, current_snapshot + 5);
            }
        }
        
        window.clear(sf::Color(8, 8, 18));
        
        // 标题
        sf::Font font;
        font.loadFromFile("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf");
        sf::Text title("FPU-α: N=32 α=0.25 — Energy Recurrence", font, 18);
        title.setPosition(10, 5);
        title.setFillColor(sf::Color(200, 220, 255));
        window.draw(title);
        
        sf::Text hint("[SPACE] toggle heatmap | [W] waveform | [←/→] browse snapshots", font, 13);
        hint.setPosition(10, 28);
        hint.setFillColor(sf::Color(120, 140, 180));
        window.draw(hint);
        
        if (show_heatmap) {
            heatmap_sprite.setPosition(10, 55);
            heatmap_sprite.setScale(1.0, 1.0);
            window.draw(heatmap_sprite);
            
            sf::Text axis_y("Mode Energy →", font, 12);
            axis_y.setPosition(10, 460);
            axis_y.setFillColor(sf::Color(100, 120, 160));
            window.draw(axis_y);
            
            sf::Text axis_x("Time →", font, 12);
            axis_x.setPosition(560, 470);
            axis_x.setFillColor(sf::Color(100, 120, 160));
            window.draw(axis_x);
        }
        
        if (show_waveform && current_snapshot < (int)energy_history.size()) {
            const vector<double>& E = energy_history[current_snapshot];
            draw_energy_waveform(window, E, 580, 600, 0.8f);
        }
        
        // 当前快照柱状图
        if (current_snapshot < (int)energy_history.size()) {
            const vector<double>& E = energy_history[current_snapshot];
            sf::Text snap_title("Mode Distribution (snap " + to_string(current_snapshot) + ")", font, 14);
            snap_title.setPosition(620, 55);
            snap_title.setFillColor(sf::Color(200, 220, 255));
            window.draw(snap_title);
            draw_mode_histogram(window, E, 620, 80, 570, 300);
        }
        
        window.display();
    }
    
    // 输出CSV用于分析
    ofstream csv("/tmp/fpu_energy.csv");
    csv << "step";
    for (int m = 1; m <= N/2-1; m++) csv << ",M" << m;
    csv << "\n";
    for (size_t s = 0; s < energy_history.size(); s++) {
        csv << s * RECORD_STEPS;
        for (double e : energy_history[s]) csv << "," << fixed << setprecision(6) << e;
        csv << "\n";
    }
    csv.close();
    cout << "CSV saved: /tmp/fpu_energy.csv" << endl;
    
    return 0;
}
