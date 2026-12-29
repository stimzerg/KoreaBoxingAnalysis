use std::ffi::{c_void, OsStr};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

use boxing_app::{build_app_icon_rgba, is_allowed_external_url};
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::platform::run_return::EventLoopExtRunReturn;
use tao::window::{Icon, WindowBuilder};
use wry::{NewWindowResponse, WebContext, WebViewBuilder};

const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
const MB_OK: u32 = 0x0;
const MB_ICONERROR: u32 = 0x10;
const MB_ICONINFORMATION: u32 = 0x40;
const SW_SHOWNORMAL: i32 = 1;

#[link(name = "kernel32")]
extern "system" {
    fn AttachConsole(dw_process_id: u32) -> i32;
}

#[link(name = "user32")]
extern "system" {
    fn MessageBoxW(
        hwnd: *mut c_void,
        lp_text: *const u16,
        lp_caption: *const u16,
        u_type: u32,
    ) -> i32;
}

#[link(name = "shell32")]
extern "system" {
    fn ShellExecuteW(
        hwnd: *mut c_void,
        lp_operation: *const u16,
        lp_file: *const u16,
        lp_parameters: *const u16,
        lp_directory: *const u16,
        n_show_cmd: i32,
    ) -> isize;
}

fn to_wide_null(s: &str) -> Vec<u16> {
    OsStr::new(s).encode_wide().chain(std::iter::once(0)).collect()
}

pub fn attach_parent_console() -> bool {
    unsafe { AttachConsole(ATTACH_PARENT_PROCESS) != 0 }
}

pub fn show_error_dialog(title: &str, message: &str) {
    let text_w = to_wide_null(message);
    let title_w = to_wide_null(title);
    unsafe {
        MessageBoxW(
            ptr::null_mut(),
            text_w.as_ptr(),
            title_w.as_ptr(),
            MB_OK | MB_ICONERROR,
        );
    }
}

pub fn show_info_dialog(title: &str, message: &str) {
    let text_w = to_wide_null(message);
    let title_w = to_wide_null(title);
    unsafe {
        MessageBoxW(
            ptr::null_mut(),
            text_w.as_ptr(),
            title_w.as_ptr(),
            MB_OK | MB_ICONINFORMATION,
        );
    }
}

pub fn open_external_url(url: &str) -> bool {
    if !is_allowed_external_url(url) {
        return false;
    }
    let op_w = to_wide_null("open");
    let url_w = to_wide_null(url);
    let result = unsafe {
        ShellExecuteW(
            ptr::null_mut(),
            op_w.as_ptr(),
            url_w.as_ptr(),
            ptr::null(),
            ptr::null(),
            SW_SHOWNORMAL,
        )
    };
    result > 32
}

/// Hosts the local web UI inside a native Windows Edge WebView2 window on the OS main thread.
pub fn run_desktop_window(url: &str, data_dir: &Path) -> Result<(), String> {
    let mut event_loop = EventLoop::new();
    let (rgba, w, h) = build_app_icon_rgba();
    let icon = Icon::from_rgba(rgba, w, h).ok();

    let window = WindowBuilder::new()
        .with_title("KoreaBoxingAnalysis")
        .with_inner_size(LogicalSize::new(1360.0, 860.0))
        .with_min_inner_size(LogicalSize::new(960.0, 640.0))
        .with_window_icon(icon)
        .build(&event_loop)
        .map_err(|e| format!("Failed to create desktop window: {e}"))?;

    let webview_data_dir = data_dir.join("webview2");
    let _ = std::fs::create_dir_all(&webview_data_dir);
    let mut web_context = WebContext::new(Some(webview_data_dir));

    // Leave drag_drop_handler unset so WebView2 keeps native HTML5 drag-and-drop for video uploads.
    let build_res = WebViewBuilder::new_with_web_context(&mut web_context)
        .with_url(url)
        .with_background_color((11, 15, 23, 255))
        .with_autoplay(true)
        .with_clipboard(true)
        .with_devtools(true)
        .with_new_window_req_handler(|target_url, _features| {
            if is_allowed_external_url(&target_url) {
                let _ = open_external_url(&target_url);
            }
            NewWindowResponse::Deny
        })
        .build(&window);

    match build_res {
        Ok(webview) => {
            event_loop.run_return(|event, _, control_flow| {
                *control_flow = ControlFlow::Wait;
                if let Event::WindowEvent {
                    event: WindowEvent::CloseRequested,
                    ..
                } = event
                {
                    *control_flow = ControlFlow::Exit;
                }
            });
            drop(webview);
            drop(web_context);
            drop(window);
            Ok(())
        }
        Err(err) => {
            drop(web_context);
            drop(window);
            let _ = open_external_url(url);
            show_info_dialog(
                "KoreaBoxingAnalysis",
                &format!(
                    "Microsoft Edge WebView2 런타임을 찾지 못해 기본 브라우저에서 열었습니다.\n\n주소: {url}\n원인: {err}\n\n사용을 마친 뒤 [확인]을 누르면 로컬 서버가 종료됩니다."
                ),
            );
            Ok(())
        }
    }
}
