// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/window_win32.cpp
 * @brief The window, with the controls of Windows and nothing else.
 */
#include "worker/window.hpp"

#include "worker/view.hpp"

#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

namespace ppokit::distributed::worker {
namespace {

constexpr UINT_PTR RefreshTimer = 1;
constexpr UINT RefreshMilliseconds = 250;
/** @brief Inside the window, in pixels of a screen at 96 dots per inch. */
constexpr int Width = 440;
constexpr int Margin = 16;

enum Control : WORD
{
    AllowButton = 100,
    RefuseButton,
    AlwaysBox,
    NewCodeButton,
    AddressToggle,
    AddressEdit,
    AddressButton,
};

std::wstring Wide(std::string const& text) { return std::filesystem::u8path(text).wstring(); }

class Window final
{
public:
    Window(Service& service, Desk& desk) : service_(service), desk_(desk)
    {
        SetProcessDPIAware();
        HDC const screen = GetDC(nullptr);
        dots_ = GetDeviceCaps(screen, LOGPIXELSX);
        ReleaseDC(nullptr, screen);
        NONCLIENTMETRICSW metrics{};
        metrics.cbSize = sizeof metrics;
        SystemParametersInfoW(SPI_GETNONCLIENTMETRICS, sizeof metrics, &metrics, 0);
        font_ = CreateFontIndirectW(&metrics.lfMessageFont);
        LOGFONTW large = metrics.lfMessageFont;
        large.lfHeight = -Scaled(28);
        large.lfWeight = FW_BOLD;
        codeFont_ = CreateFontIndirectW(&large);

        WNDCLASSW kind{};
        kind.lpfnWndProc = &Window::Dispatch;
        kind.hInstance = GetModuleHandleW(nullptr);
        // IDC_ARROW and IDI_APPLICATION, whose names have the type of the ANSI functions here.
        kind.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
        kind.hIcon = LoadIconW(nullptr, MAKEINTRESOURCEW(32512));
        kind.hbrBackground = reinterpret_cast<HBRUSH>(static_cast<INT_PTR>(COLOR_BTNFACE + 1));
        kind.lpszClassName = L"PPOKitWorker";
        RegisterClassW(&kind);
        window_ = CreateWindowExW(WS_EX_CONTROLPARENT, kind.lpszClassName, L"PPOStudio worker", Style, CW_USEDEFAULT, CW_USEDEFAULT, Scaled(Width), Scaled(200),
            nullptr, nullptr, kind.hInstance, this);
        if (window_ == nullptr) throw std::runtime_error("the window cannot be created (error " + std::to_string(GetLastError()) + ")");

        name_ = Make(L"STATIC", "", SS_CENTER | SS_NOPREFIX, 0);
        code_ = Make(L"STATIC", "", SS_CENTER | SS_NOPREFIX, 0);
        SendMessageW(code_, WM_SETFONT, reinterpret_cast<WPARAM>(codeFont_), TRUE);
        state_ = Make(L"STATIC", "", SS_CENTER | SS_NOPREFIX, 0);
        problem_ = Make(L"STATIC", "", SS_CENTER | SS_NOPREFIX, 0);
        question_ = Make(L"STATIC", "", SS_LEFT | SS_NOPREFIX, 0);
        always_ = Make(L"BUTTON", AlwaysText, BS_AUTOCHECKBOX | WS_TABSTOP, AlwaysBox);
        allow_ = Make(L"BUTTON", "Allow", BS_PUSHBUTTON | WS_TABSTOP, AllowButton);
        refuse_ = Make(L"BUTTON", "Refuse", BS_PUSHBUTTON | WS_TABSTOP, RefuseButton);
        newCode_ = Make(L"BUTTON", "New code", BS_PUSHBUTTON | WS_TABSTOP, NewCodeButton);
        addressToggle_ = Make(L"BUTTON", "Connect by address...", BS_PUSHBUTTON | WS_TABSTOP, AddressToggle);
        address_ = Make(L"EDIT", "", ES_AUTOHSCROLL | WS_BORDER | WS_TABSTOP, AddressEdit);
        connect_ = Make(L"BUTTON", "Connect", BS_PUSHBUTTON | WS_TABSTOP, AddressButton);
        Refresh();
        Arrange();
        SetTimer(window_, RefreshTimer, RefreshMilliseconds, nullptr);
        ShowWindow(window_, SW_SHOWNORMAL);
    }

    ~Window()
    {
        if (window_ != nullptr) DestroyWindow(window_);
        DeleteObject(font_);
        DeleteObject(codeFont_);
    }
    Window(Window const&) = delete;
    Window& operator=(Window const&) = delete;

    void Run()
    {
        MSG message;
        while (GetMessageW(&message, nullptr, 0, 0) > 0)
        {
            if (IsDialogMessageW(window_, &message)) continue;
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }

private:
    static constexpr DWORD Style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX | WS_CLIPCHILDREN;

    int Scaled(int pixels) const noexcept { return MulDiv(pixels, dots_, 96); }

    HWND Make(wchar_t const* kind, std::string const& text, DWORD style, WORD control)
    {
        HWND const made = CreateWindowExW(0, kind, Wide(text).c_str(), WS_CHILD | style, 0, 0, 0, 0, window_,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(control)), GetModuleHandleW(nullptr), nullptr);
        if (made == nullptr) throw std::runtime_error("the window cannot be created (error " + std::to_string(GetLastError()) + ")");
        SendMessageW(made, WM_SETFONT, reinterpret_cast<WPARAM>(font_), TRUE);
        return made;
    }

    static LRESULT CALLBACK Dispatch(HWND window, UINT message, WPARAM first, LPARAM second)
    {
        if (message == WM_NCCREATE)
            SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW const*>(second)->lpCreateParams));
        auto* const self = reinterpret_cast<Window*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (self != nullptr)
        {
            // Nothing may be thrown through Windows.
            try
            {
                if (self->Handle(message, first)) return 0;
            }
            catch (std::exception const& error)
            {
                self->Tell(error.what());
                return 0;
            }
        }
        return DefWindowProcW(window, message, first, second);
    }

    bool Handle(UINT message, WPARAM first)
    {
        switch (message)
        {
        case WM_TIMER: Refresh(); return true;
        case WM_COMMAND: Press(LOWORD(first)); return true;
        case WM_CLOSE:
            if (!view_.helping || Confirm(CloseWarning)) DestroyWindow(window_);
            return true;
        case WM_DESTROY:
            window_ = nullptr;
            PostQuitMessage(0);
            return true;
        default: return false;
        }
    }

    void Press(WORD control)
    {
        switch (control)
        {
        case AllowButton:
        case RefuseButton:
            desk_.Answer(view_.questionNumber, Decide(control == AllowButton, SendMessageW(always_, BM_GETCHECK, 0, 0) == BST_CHECKED));
            break;
        case NewCodeButton:
            if (Confirm(NewCodeWarning)) service_.NewCode();
            break;
        case AddressToggle:
            byAddress_ = !byAddress_;
            Arrange();
            if (byAddress_) SetFocus(address_);
            break;
        case AddressButton:
        {
            std::array<wchar_t, 64> text{};
            GetWindowTextW(address_, text.data(), static_cast<int>(text.size()));
            service_.ConnectTo(std::filesystem::path(text.data()).u8string());
            break;
        }
        default: return;
        }
        Refresh();
    }

    bool Confirm(char const* question) { return MessageBoxW(window_, Wide(question).c_str(), L"PPOStudio worker", MB_YESNO | MB_ICONQUESTION | MB_DEFBUTTON2) == IDYES; }
    void Tell(std::string const& text) { MessageBoxW(window_, Wide(text).c_str(), L"PPOStudio worker", MB_OK | MB_ICONWARNING); }

    void Refresh()
    {
        View const view = MakeView(service_.Now());
        if (view == view_) return;
        bool const asked = view.questionNumber != 0 && view.questionNumber != view_.questionNumber;
        view_ = view;
        SetWindowTextW(name_, Wide(view.name).c_str());
        SetWindowTextW(code_, Wide(view.code).c_str());
        SetWindowTextW(state_, Wide(view.state).c_str());
        SetWindowTextW(problem_, Wide(view.problem).c_str());
        SetWindowTextW(question_, Wide(view.question).c_str());
        if (asked)
        {
            SendMessageW(always_, BM_SETCHECK, BST_UNCHECKED, 0);
            FLASHWINFO flash{sizeof flash, window_, FLASHW_ALL | FLASHW_TIMERNOFG, 0, 0};
            FlashWindowEx(&flash);
        }
        Arrange();
    }

    /** @brief Places a control, or hides it. */
    void Put(HWND control, bool visible, int left, int top, int width, int height)
    {
        ShowWindow(control, visible ? SW_SHOWNA : SW_HIDE);
        if (visible) MoveWindow(control, Scaled(left), Scaled(top), Scaled(width), Scaled(height), TRUE);
    }

    /** @brief Puts what is to be seen from top to bottom, and gives the window the height it takes. */
    void Arrange()
    {
        constexpr int Inside = Width - 2 * Margin;
        constexpr int Gap = 8;
        int top = Margin;
        Put(name_, true, Margin, top, Inside, 18);
        top += 18 + Gap;
        Put(code_, true, Margin, top, Inside, 40);
        top += 40 + Gap;
        int const stateHeight = view_.state.find('\n') == std::string::npos ? 18 : 34;
        Put(state_, true, Margin, top, Inside, stateHeight);
        top += stateHeight + Gap;
        bool const problem = !view_.problem.empty();
        Put(problem_, problem, Margin, top, Inside, 34);
        if (problem) top += 34 + Gap;
        bool const asked = view_.questionNumber != 0;
        Put(question_, asked, Margin, top, Inside, 66);
        Put(always_, asked, Margin, top + 66 + Gap, Inside, 20);
        Put(allow_, asked, Width - Margin - 196, top + 94 + Gap, 94, 26);
        Put(refuse_, asked, Width - Margin - 94, top + 94 + Gap, 94, 26);
        if (asked) top += 94 + 26 + 3 * Gap;
        Put(newCode_, true, Margin, top, 100, 26);
        Put(addressToggle_, true, Width - Margin - 170, top, 170, 26);
        top += 26 + Gap;
        Put(address_, byAddress_, Margin, top + 2, Inside - 102, 22);
        Put(connect_, byAddress_, Width - Margin - 94, top, 94, 26);
        if (byAddress_) top += 26 + Gap;
        RECT area{0, 0, Scaled(Width), Scaled(top + Margin - Gap)};
        AdjustWindowRect(&area, Style, FALSE);
        SetWindowPos(window_, nullptr, 0, 0, area.right - area.left, area.bottom - area.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    }

    Service& service_;
    Desk& desk_;
    int dots_ = 96;
    HFONT font_ = nullptr;
    HFONT codeFont_ = nullptr;
    HWND window_ = nullptr;
    HWND name_ = nullptr;
    HWND code_ = nullptr;
    HWND state_ = nullptr;
    HWND problem_ = nullptr;
    HWND question_ = nullptr;
    HWND always_ = nullptr;
    HWND allow_ = nullptr;
    HWND refuse_ = nullptr;
    HWND newCode_ = nullptr;
    HWND addressToggle_ = nullptr;
    HWND address_ = nullptr;
    HWND connect_ = nullptr;
    bool byAddress_ = false;
    View view_;
};

} // namespace

void RunWindow(Service& service, Desk& desk) { Window(service, desk).Run(); }

void ShowProblem(std::string const& text) noexcept
{
    try
    {
        MessageBoxW(nullptr, Wide(text).c_str(), L"PPOStudio worker", MB_OK | MB_ICONERROR);
    }
    catch (std::exception const&) {}
}

bool LeaveOwnConsole() noexcept
{
    DWORD process = 0;
    if (GetConsoleProcessList(&process, 1) != 1) return false;
    FreeConsole();
    return true;
}

} // namespace ppokit::distributed::worker
