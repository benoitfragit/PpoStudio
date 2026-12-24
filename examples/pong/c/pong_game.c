// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/* A complete game in plain C, played by the agent you trained: no PPOStudio, no library.
 *
 *   ppokit-run export --project <your project> --output pong_policy.h
 *   cc -std=c99 -O2 pong_game.c -o pong_game -lm
 *   ./pong_game          watch one game
 *   ./pong_game 1000     play 1000 games without drawing, print the score
 */
#define POLICY_IMPLEMENTATION
#include "pong_policy.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* The rules of the template (task.hpp). The court goes from 0 to 1, y upwards. */
#define HALF_PADDLE 0.1f
#define PADDLE_STEP 0.04f
#define RADIUS 0.02f
#define SPEED 0.025f
#define GOAL 5

static long steps, moves; /* how often the paddle moves, for the last line */

typedef struct { float x, y, vx, vy, paddle; int returns, missed; } game;

static float between(float low, float high) { return low + (high - low) * (float)rand() / (float)RAND_MAX; }
static float clamp(float v, float low, float high) { return v < low ? low : v > high ? high : v; }

static void aim(game* g, float side, float up)
{
    float length = sqrtf(side * side + up * up);
    g->vx = SPEED * side / length;
    g->vy = SPEED * up / length;
}

static void start(game* g)
{
    g->x = between(0.1f, 0.9f);
    g->y = between(0.6f, 0.9f);
    g->paddle = 0.5f;
    g->returns = g->missed = 0;
    aim(g, between(-0.5f, 0.5f), -1.0f);
}

static void step(game* g, int move) /* 0 left, 1 stay, 2 right */
{
    g->paddle = clamp(g->paddle + (float)(move - 1) * PADDLE_STEP, HALF_PADDLE, 1.0f - HALF_PADDLE);
    g->x += g->vx;
    g->y += g->vy;
    if (g->x < RADIUS) { g->x = 2 * RADIUS - g->x; g->vx = -g->vx; }
    if (g->x > 1 - RADIUS) { g->x = 2 * (1 - RADIUS) - g->x; g->vx = -g->vx; }
    if (g->y > 1 - RADIUS) { g->y = 2 * (1 - RADIUS) - g->y; g->vy = -g->vy; }
    if (g->y > RADIUS || g->vy > 0) return;
    float offset = (g->x - g->paddle) / (HALF_PADDLE + RADIUS);
    if (fabsf(offset) > 1) { g->missed = 1; return; }
    float side = clamp(offset * 0.7f + between(-0.4f, 0.4f), -0.7f, 0.7f);
    g->y = 2 * RADIUS - g->y;
    g->returns++;
    aim(g, side, sqrtf(1 - side * side));
}

/* The only part that talks to the agent. */
static int ask_agent(policy_state* agent, game const* g)
{
    /* Same numbers, same order, same scale as Observe() in task.hpp. */
    float observation[POLICY_OBSERVATION_SIZE] = {
        2 * g->x - 1, 2 * g->y - 1, g->vx / SPEED, g->vy / SPEED, 2 * g->paddle - 1};
    float action[POLICY_ACTION_SIZE];
    policy_act(agent, observation, action);
    return (int)action[0];
}

static void draw(game const* g)
{
    enum { W = 40, H = 16 };
    int ball_x = (int)(g->x * W), ball_row = (int)((1 - g->y) * H);
    clock_t const next = clock() + CLOCKS_PER_SEC / 15;
    while (clock() < next) {} /* 15 pictures per second, in standard C */
    printf("\033[H\033[J"); /* clear the terminal */
    printf("returns %d / %d\n", g->returns, GOAL);
    for (int row = 0; row < H; ++row) {
        putchar('|');
        for (int x = 0; x < W; ++x) putchar(row == ball_row && x == ball_x ? 'O' : ' ');
        puts("|");
    }
    putchar(' ');
    for (int x = 0; x < W; ++x) putchar(fabsf(((float)x + 0.5f) / W - g->paddle) <= HALF_PADDLE ? '=' : ' ');
    putchar('\n');
    fflush(stdout);
}

static int play(policy_state* agent, int show)
{
    game g;
    start(&g);
    policy_reset(agent); /* once per game */
    for (int i = 0; i < 1000 && !g.missed && g.returns < GOAL; ++i) {
        int move = ask_agent(agent, &g);
        step(&g, move);
        ++steps;
        moves += move != 1;
        if (show && i % 2 == 0) draw(&g);
    }
    if (show) draw(&g);
    return g.returns >= GOAL;
}

int main(int argc, char** argv)
{
    policy_state agent;
    int games = argc > 1 ? atoi(argv[1]) : 1, won = 0;
    for (int i = 0; i < games; ++i) won += play(&agent, argc < 2);
    printf("won %d of %d, moved on %.0f %% of the steps\n", won, games, steps ? 100.0 * (double)moves / (double)steps : 0.0);
    return 0;
}
